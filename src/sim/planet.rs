use rayon::prelude::*;
use std::f32::consts::PI;

pub const GRID_W: usize = 1280;
pub const GRID_H: usize = 640;
pub const TEX_SCALE: usize = 2;
pub const TEX_W: usize = GRID_W * TEX_SCALE;
pub const TEX_H: usize = GRID_H * TEX_SCALE;

pub const OFFWORLD_W: usize = 400;
pub const OFFWORLD_H: usize = 200;
pub const OFFWORLD_TEX_W: usize = OFFWORLD_W * TEX_SCALE;
pub const OFFWORLD_TEX_H: usize = OFFWORLD_H * TEX_SCALE;

/// Coarse simulation chunk size in tiles.  This intentionally matches the
/// statistical cohort grid so a dirty chunk can be handed directly to the
/// off-camera systems.
pub const CHUNK_TILES: usize = 80;
pub const CHUNK_COLS: usize = GRID_W / CHUNK_TILES;
pub const CHUNK_ROWS: usize = GRID_H / CHUNK_TILES;
pub const CHUNK_COUNT: usize = CHUNK_COLS * CHUNK_ROWS;
const CHUNK_WORDS: usize = (CHUNK_COUNT + 63) / 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Biome {
    DeepOcean,
    ShallowWater,
    Beach,
    Desert,
    Savanna,
    Grassland,
    Forest,
    Taiga,
    Tundra,
    Mountain,
    SnowPeak,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapOverlay {
    Biome,
    Temperature,
    Biomass,
}

impl Biome {
    pub fn name(self) -> &'static str {
        match self {
            Biome::DeepOcean => "Deep Ocean",
            Biome::ShallowWater => "Shallow Water",
            Biome::Beach => "Beach",
            Biome::Desert => "Desert",
            Biome::Savanna => "Savanna",
            Biome::Grassland => "Grassland",
            Biome::Forest => "Forest",
            Biome::Taiga => "Taiga",
            Biome::Tundra => "Tundra",
            Biome::Mountain => "Mountain",
            Biome::SnowPeak => "Snow Peak",
        }
    }

    pub fn is_water(self) -> bool {
        matches!(self, Biome::DeepOcean | Biome::ShallowWater)
    }

    pub fn carrying_capacity(self) -> f32 {
        match self {
            Biome::DeepOcean | Biome::ShallowWater | Biome::SnowPeak => 0.0,
            Biome::Desert => 0.10,
            Biome::Mountain => 0.16,
            Biome::Tundra => 0.22,
            Biome::Beach => 0.25,
            Biome::Taiga => 0.58,
            Biome::Savanna => 0.68,
            Biome::Grassland => 0.88,
            Biome::Forest => 1.00,
        }
    }

    pub fn base_color(self) -> [u8; 3] {
        match self {
            Biome::DeepOcean => [16, 48, 102],
            Biome::ShallowWater => [36, 108, 174],
            Biome::Beach => [222, 206, 150],
            Biome::Desert => [218, 180, 110],
            Biome::Savanna => [166, 174, 78],
            Biome::Grassland => [86, 162, 66],
            Biome::Forest => [40, 116, 48],
            Biome::Taiga => [54, 106, 78],
            Biome::Tundra => [146, 162, 148],
            Biome::Mountain => [118, 112, 106],
            Biome::SnowPeak => [238, 244, 250],
        }
    }
}

pub struct Planet {
    pub elevation: Vec<f32>,
    /// Climatological baseline moisture from terrain generation. This is the
    /// static "where the world is normally wet" field; it is NOT daily weather.
    pub moisture: Vec<f32>,
    pub base_temp: Vec<f32>,
    pub temp: Vec<f32>,
    pub biomass: Vec<f32>,
    pub ore: Vec<f32>,
    /// Dynamic daily rainfall intensity (0..~1), rewritten by WeatherSystem.
    pub rainfall: Vec<f32>,
    /// Plant-available water in the top soil (0..soil capacity).
    pub soil_moisture: Vec<f32>,
    /// Slow-moving soil fertility (0.02..1). Fire, erosion, overgrazing and
    /// prolonged drought reduce it; recovery is intentionally very slow.
    pub soil_fertility: Vec<f32>,
    /// Local flood water depth proxy (0..1), from rainfall/runoff excess.
    pub standing_water: Vec<f32>,
    /// Active fire intensity per tile (0..1). 0 means no fire.
    pub fire: Vec<f32>,
    pub road: Vec<u8>,
    /// Utility coverage painted by the infrastructure layer (0..255). These
    /// layers are visual/telemetry outputs; the authoritative network graph
    /// lives in `sim::infrastructure`.
    pub water_service: Vec<u8>,
    pub sewer_service: Vec<u8>,
    pub power_service: Vec<u8>,
    pub telecom_service: Vec<u8>,
    pub biome: Vec<Biome>,
    pub river: Vec<bool>,
    pub hillshade: Vec<f32>,
    /// Building id occupying each tile (0 = free). This is the authoritative
    /// multi-tile land reservation used for placement and future interiors.
    pub building_id: Vec<u32>,
    /// Dirty-chunk bitmask.  Terrain consumers (cohorts, future renderers and
    /// minimaps) can skip chunks that have not changed since the last frame.
    pub dirty_chunks: Vec<u64>,
    pub dirty_chunk_count: usize,
    pub land_tiles: usize,
    pub total_biomass: f64,
    pub mean_surface_temp_c: f32,
}

impl Planet {
    pub fn generate(seed: u64) -> Self {
        let len = GRID_W * GRID_H;
        let mut elevation = vec![0.0; len];
        let mut moisture = vec![0.0; len];
        let mut base_temp = vec![0.0; len];
        let mut temp = vec![0.0; len];
        let mut biomass = vec![0.0; len];
        let mut ore = vec![0.0; len];
        let road = vec![0_u8; len];
        let water_service = vec![0_u8; len];
        let sewer_service = vec![0_u8; len];
        let power_service = vec![0_u8; len];
        let telecom_service = vec![0_u8; len];
        let mut biome = vec![Biome::DeepOcean; len];
        let mut river = vec![false; len];

        let rows_data: Vec<(usize, Vec<(f32, f32, f32, Biome, f32, f32)>)> = (0..GRID_H)
            .into_par_iter()
            .map(|y| {
                let lat = (y as f32 / (GRID_H - 1) as f32) * 2.0 - 1.0;
                let abs_lat = lat.abs();
                let mut row_vals = Vec::with_capacity(GRID_W);

                for x in 0..GRID_W {
                    let angle = (x as f32 / GRID_W as f32) * 2.0 * PI;
                    let nx = angle.cos() * 1.75;
                    let nz = angle.sin() * 1.75;
                    let ny = lat * 2.15;

                    let e_continent = fbm3(nx, ny, nz, seed, 5);
                    let e_ridge = fbm3(nx * 3.2 + 4.2, ny * 3.2 - 1.7, nz * 3.2, seed ^ 0x55AA, 4);
                    let e_fine = fbm3(nx * 8.5 - 2.1, ny * 8.5 + 3.4, nz * 8.5, seed ^ 0xA11C, 2);
                    let e = (e_continent * 0.70 + e_ridge * 0.22 + e_fine * 0.08).clamp(0.0, 1.0);

                    let m = fbm3(
                        nx * 1.9 + 11.3,
                        ny * 1.9 + 7.1,
                        nz * 1.9 - 3.4,
                        seed ^ 0x9E37_79B9,
                        4,
                    )
                    .clamp(0.0, 1.0);

                    let lat_temp = 32.0 - 54.0 * abs_lat.powf(1.35);
                    let elev_penalty = ((e - 0.44).max(0.0)) * 42.0;
                    let t = lat_temp - elev_penalty;
                    let b = classify_biome(e, m, t);
                    let cap = b.carrying_capacity();

                    let ore_val = if matches!(b, Biome::Mountain | Biome::SnowPeak | Biome::Tundra)
                    {
                        fbm3(nx * 9.0, ny * 9.0, nz * 9.0, seed ^ 0xBEEF, 2)
                    } else if !b.is_water() && e > 0.56 {
                        0.35
                    } else {
                        0.0
                    };

                    row_vals.push((e, m, t, b, cap * 0.74, ore_val));
                }
                (y, row_vals)
            })
            .collect();

        let mut land_tiles = 0;
        for (y, row_vals) in rows_data {
            let row = y * GRID_W;
            for (x, (e, m, t, b, bio, o)) in row_vals.into_iter().enumerate() {
                let idx = row + x;
                elevation[idx] = e;
                moisture[idx] = m;
                base_temp[idx] = t;
                temp[idx] = t;
                biome[idx] = b;
                biomass[idx] = bio;
                ore[idx] = o;
                if !b.is_water() {
                    land_tiles += 1;
                }
            }
        }

        // Carve procedural rivers across continents
        let mut river_starts = Vec::new();
        for y in 40..(GRID_H - 40) {
            for x in 0..GRID_W {
                let idx = y * GRID_W + x;
                if elevation[idx] > 0.67
                    && moisture[idx] > 0.55
                    && hash3(x as i32, y as i32, 7, seed) > 0.985
                {
                    river_starts.push((x, y));
                }
            }
        }
        for (sx, sy) in river_starts.into_iter().take(85) {
            let mut cx = sx as i32;
            let mut cy = sy as i32;
            for _ in 0..260 {
                let cidx = (cy as usize) * GRID_W + (cx.rem_euclid(GRID_W as i32) as usize);
                if biome[cidx].is_water() {
                    break;
                }
                river[cidx] = true;
                moisture[cidx] = (moisture[cidx] + 0.28).min(1.0);
                biomass[cidx] = (biomass[cidx] + 0.22).min(1.0);

                let mut best_nx = cx;
                let mut best_ny = cy;
                let mut best_e = elevation[cidx];
                for &(ox, oy) in &[
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (1, 1),
                    (-1, 1),
                    (1, -1),
                ] {
                    let ny = (cy + oy).clamp(1, (GRID_H - 2) as i32);
                    let nx = cx + ox;
                    let nidx = (ny as usize) * GRID_W + (nx.rem_euclid(GRID_W as i32) as usize);
                    if !river[nidx] && elevation[nidx] < best_e {
                        best_e = elevation[nidx];
                        best_nx = nx;
                        best_ny = ny;
                    }
                }
                if best_nx == cx && best_ny == cy {
                    break;
                }
                cx = best_nx;
                cy = best_ny;
            }
        }

        // Precompute relief hillshade
        let mut hillshade = vec![1.0_f32; len];
        for y in 1..(GRID_H - 1) {
            for x in 0..GRID_W {
                let xl = Self::wrap_x(x as i32 - 1);
                let xr = Self::wrap_x(x as i32 + 1);
                let dx = elevation[y * GRID_W + xr] - elevation[y * GRID_W + xl];
                let dy = elevation[(y + 1) * GRID_W + x] - elevation[(y - 1) * GRID_W + x];
                hillshade[y * GRID_W + x] = (1.0 - (dx + dy) * 2.8).clamp(0.65, 1.26);
            }
        }

        // Initial soil state: moist lowlands start wetter, deserts start dry.
        // These are approximations; WeatherSystem integrates the real balance.
        let mut rainfall = vec![0.0_f32; len];
        let mut soil_moisture = vec![0.0_f32; len];
        let mut soil_fertility = vec![0.0_f32; len];
        let standing_water = vec![0.0_f32; len];
        let fire = vec![0.0_f32; len];
        for i in 0..len {
            let cap = soil_capacity(biome[i], river[i]);
            rainfall[i] = if biome[i].is_water() {
                0.0
            } else {
                (moisture[i] * 0.35).clamp(0.0, 1.0)
            };
            soil_moisture[i] = if biome[i].is_water() {
                1.0
            } else {
                (moisture[i] * 0.80 * cap).clamp(0.0, cap)
            };
            soil_fertility[i] = if biome[i].is_water() {
                0.0
            } else {
                (0.55 + 0.40 * biome[i].carrying_capacity() + if river[i] { 0.05 } else { 0.0 })
                    .clamp(0.35, 0.98)
            };
        }

        let mut planet = Self {
            elevation,
            moisture,
            base_temp,
            temp,
            biomass,
            ore,
            rainfall,
            soil_moisture,
            soil_fertility,
            standing_water,
            fire,
            road,
            water_service,
            sewer_service,
            power_service,
            telecom_service,
            biome,
            river,
            hillshade,
            building_id: vec![0; len],
            dirty_chunks: vec![0; CHUNK_WORDS],
            dirty_chunk_count: 0,
            land_tiles,
            total_biomass: 0.0,
            mean_surface_temp_c: 15.0,
        };
        planet.recompute_aggregates();
        planet
    }

    pub fn update(&mut self, dt_days: f32, season_factor: f32) {
        if dt_days <= 0.0 {
            return;
        }
        let growth_dt = dt_days.min(2.0);
        let base_temp = &self.base_temp;
        let biome = &self.biome;
        let river = &self.river;
        let soil = &self.soil_moisture;
        let fertility = &self.soil_fertility;

        let stats: (f64, f64) = self
            .temp
            .par_chunks_mut(GRID_W)
            .zip(self.biomass.par_chunks_mut(GRID_W))
            .enumerate()
            .map(|(y, (t_row, b_row))| {
                let lat = (y as f32 / (GRID_H - 1) as f32) * 2.0 - 1.0;
                let seasonal_shift = -lat * season_factor * 14.0;
                let row_off = y * GRID_W;
                let mut row_bio = 0.0_f64;
                let mut row_temp = 0.0_f64;

                for x in 0..GRID_W {
                    let idx = row_off + x;
                    let t = base_temp[idx] + seasonal_shift;
                    t_row[x] = t;
                    row_temp += t as f64;

                    let b = biome[idx];
                    if !b.is_water() {
                        // Fertility is the slow "can this land still support
                        // plants" term. Drought/fire/overgrazing lower it.
                        let mut cap = b.carrying_capacity() * (0.32 + 0.68 * fertility[idx]);
                        if river[idx] {
                            cap = (cap + 0.25).min(1.0);
                        }
                        let temp_factor = ((t + 4.0) / 22.0).clamp(0.05, 1.15);
                        // Soil moisture controls how fast the remaining
                        // vegetation can regrow. This is a bulk approximation,
                        // not a per-species water model.
                        let water_factor = (0.18 + 0.95 * soil[idx]).clamp(0.06, 1.10);
                        let cur = b_row[x];
                        if cur < cap {
                            let regen = 0.045
                                * cap
                                * temp_factor
                                * water_factor
                                * growth_dt
                                * (1.0 - cur / cap.max(0.001));
                            b_row[x] = (cur + regen).min(cap);
                        }
                        row_bio += b_row[x] as f64;
                    }
                }
                (row_bio, row_temp)
            })
            .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));

        self.total_biomass = stats.0;
        self.mean_surface_temp_c = (stats.1 / (GRID_W * GRID_H) as f64) as f32;
    }

    fn recompute_aggregates(&mut self) {
        let mut sum_b = 0.0_f64;
        let mut sum_t = 0.0_f64;
        for i in 0..self.biomass.len() {
            sum_b += self.biomass[i] as f64;
            sum_t += self.temp[i] as f64;
        }
        self.total_biomass = sum_b;
        self.mean_surface_temp_c = (sum_t / self.biomass.len() as f64) as f32;
    }

    #[inline]
    pub fn wrap_x(x: i32) -> usize {
        x.rem_euclid(GRID_W as i32) as usize
    }

    #[inline]
    pub fn clamp_y(y: i32) -> usize {
        y.clamp(0, (GRID_H - 1) as i32) as usize
    }

    #[inline]
    pub fn idx_at(&self, x: f32, y: f32) -> usize {
        let gx = Self::wrap_x(x.floor() as i32);
        let gy = Self::clamp_y(y.floor() as i32);
        gy * GRID_W + gx
    }

    /// Small deterministic world used by unit tests that only need valid
    /// arrays (no terrain generation cost).
    #[cfg(test)]
    pub(crate) fn flat_test() -> Self {
        let len = GRID_W * GRID_H;
        Self {
            elevation: vec![0.5; len],
            moisture: vec![0.5; len],
            base_temp: vec![15.0; len],
            temp: vec![15.0; len],
            biomass: vec![0.5; len],
            ore: vec![0.0; len],
            rainfall: vec![0.0; len],
            soil_moisture: vec![0.5; len],
            soil_fertility: vec![0.8; len],
            standing_water: vec![0.0; len],
            fire: vec![0.0; len],
            road: vec![0; len],
            water_service: vec![0; len],
            sewer_service: vec![0; len],
            power_service: vec![0; len],
            telecom_service: vec![0; len],
            biome: vec![Biome::Grassland; len],
            river: vec![false; len],
            hillshade: vec![1.0; len],
            building_id: vec![0; len],
            land_tiles: len,
            total_biomass: len as f64 * 0.5,
            mean_surface_temp_c: 15.0,
            dirty_chunks: vec![0u64; CHUNK_COUNT.div_ceil(64)],
            dirty_chunk_count: 0,
        }
    }

    pub fn is_water_at(&self, x: f32, y: f32) -> bool {
        self.biome[self.idx_at(x, y)].is_water()
    }

    /// Water-holding capacity of the top soil at a world position.
    pub fn soil_capacity_at(&self, x: f32, y: f32) -> f32 {
        let idx = self.idx_at(x, y);
        soil_capacity(self.biome[idx], self.river[idx])
    }

    /// Normalized plant-available water at a world position.
    pub fn soil_water_ratio(&self, x: f32, y: f32) -> f32 {
        let idx = self.idx_at(x, y);
        let cap = self.soil_capacity_at(x, y).max(0.05);
        (self.soil_moisture[idx] / cap).clamp(0.0, 1.0)
    }

    /// Apply irrigation to the topsoil, capped by the tile's holding capacity.
    pub fn irrigate_at(&mut self, x: f32, y: f32, amount: f32) -> f32 {
        let idx = self.idx_at(x, y);
        let cap = soil_capacity(self.biome[idx], self.river[idx]).max(0.05);
        let before = self.soil_moisture[idx];
        self.soil_moisture[idx] = (before + amount.max(0.0)).min(cap);
        self.mark_chunk_dirty_at(x, y);
        self.soil_moisture[idx] - before
    }

    /// Slow nutrient/fertility enrichment from fallow, legumes or manure.
    pub fn enrich_soil_at(&mut self, x: f32, y: f32, amount: f32) {
        let idx = self.idx_at(x, y);
        self.soil_fertility[idx] = (self.soil_fertility[idx] + amount.max(0.0)).min(1.0);
    }

    /// Slow nutrient/fertility depletion from cropping, erosion or overgrazing.
    pub fn deplete_soil_at(&mut self, x: f32, y: f32, amount: f32) {
        let idx = self.idx_at(x, y);
        self.soil_fertility[idx] = (self.soil_fertility[idx] - amount.max(0.0)).max(0.02);
    }

    /// Coarse chunk index for a world position (x wraps, y clamps).
    #[inline]
    pub fn chunk_index_at(&self, x: f32, y: f32) -> usize {
        let cx = ((x / CHUNK_TILES as f32).floor() as i32).rem_euclid(CHUNK_COLS as i32) as usize;
        let cy =
            ((y / CHUNK_TILES as f32).floor() as i32).clamp(0, (CHUNK_ROWS - 1) as i32) as usize;
        cy * CHUNK_COLS + cx
    }

    #[inline]
    pub fn is_chunk_dirty(&self, chunk: usize) -> bool {
        if chunk >= CHUNK_COUNT {
            return false;
        }
        (self.dirty_chunks[chunk / 64] & (1u64 << (chunk % 64))) != 0
    }

    #[inline]
    pub fn mark_chunk_dirty(&mut self, chunk: usize) {
        if chunk >= CHUNK_COUNT {
            return;
        }
        let word = chunk / 64;
        let bit = 1u64 << (chunk % 64);
        if (self.dirty_chunks[word] & bit) == 0 {
            self.dirty_chunks[word] |= bit;
            self.dirty_chunk_count += 1;
        }
    }

    #[inline]
    pub fn mark_chunk_dirty_at(&mut self, x: f32, y: f32) {
        let chunk = self.chunk_index_at(x, y);
        self.mark_chunk_dirty(chunk);
    }

    /// Snapshot of dirty chunk indices.  Consumers should clear the map after
    /// processing (or use it as a hint and rely on `last_update_day` for
    /// correctness in the cohort layers).
    pub fn dirty_chunk_indices(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.dirty_chunk_count);
        for word in 0..self.dirty_chunks.len() {
            let mut bits = self.dirty_chunks[word];
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                let idx = word * 64 + bit;
                if idx < CHUNK_COUNT {
                    out.push(idx);
                }
                bits &= bits - 1;
            }
        }
        out
    }

    pub fn clear_dirty_chunks(&mut self) {
        self.dirty_chunks.fill(0);
        self.dirty_chunk_count = 0;
    }

    /// Cheap coarse sample of one statistical region.  Returns
    /// `(land_fraction, mean_carrying_capacity, mean_biomass)` and samples a
    /// bounded grid so even a huge region costs only a few hundred reads.
    pub fn cohort_region_sample(&self, region: usize) -> (f32, f32, f32) {
        let cx = region % CHUNK_COLS;
        let cy = (region / CHUNK_COLS).min(CHUNK_ROWS - 1);
        let x0 = cx * CHUNK_TILES;
        let y0 = cy * CHUNK_TILES;
        let stride = 8usize;
        let mut land = 0usize;
        let mut samples = 0usize;
        let mut cap_sum = 0.0f32;
        let mut bio_sum = 0.0f32;
        let mut y = y0;
        while y < y0 + CHUNK_TILES && y < GRID_H {
            let mut x = x0;
            while x < x0 + CHUNK_TILES && x < GRID_W {
                let idx = y * GRID_W + x;
                samples += 1;
                let b = self.biome[idx];
                if !b.is_water() {
                    land += 1;
                    cap_sum += b.carrying_capacity();
                    bio_sum += self.biomass[idx];
                }
                x += stride;
            }
            y += stride;
        }
        if samples == 0 {
            return (0.0, 0.0, 0.0);
        }
        let land_fraction = land as f32 / samples as f32;
        let mean_cap = if land > 0 { cap_sum / land as f32 } else { 0.0 };
        let mean_bio = if land > 0 { bio_sum / land as f32 } else { 0.0 };
        (land_fraction, mean_cap, mean_bio)
    }

    /// Apply aggregate grazing pressure over a whole region.  This lets
    /// off-camera cohorts affect the same biomass field as nearby agents
    /// without iterating all 6400 tiles at full frequency.
    pub fn graze_region(&mut self, region: usize, amount: f32) -> f32 {
        if amount <= 0.0 {
            return 0.0;
        }
        let cx = region % CHUNK_COLS;
        let cy = (region / CHUNK_COLS).min(CHUNK_ROWS - 1);
        let x0 = cx * CHUNK_TILES;
        let y0 = cy * CHUNK_TILES;
        let stride = 4usize;
        let mut land_tiles: Vec<usize> = Vec::new();
        let mut y = y0;
        while y < y0 + CHUNK_TILES && y < GRID_H {
            let mut x = x0;
            while x < x0 + CHUNK_TILES && x < GRID_W {
                let idx = y * GRID_W + x;
                if !self.biome[idx].is_water() && self.biomass[idx] > 0.0 {
                    land_tiles.push(idx);
                }
                x += stride;
            }
            y += stride;
        }
        if land_tiles.is_empty() {
            return 0.0;
        }
        let per_tile = amount / land_tiles.len() as f32;
        let mut eaten_total = 0.0f32;
        for idx in land_tiles {
            let eaten = self.biomass[idx].min(per_tile);
            self.biomass[idx] -= eaten;
            eaten_total += eaten;
        }
        self.mark_chunk_dirty(region);
        eaten_total
    }

    /// Surface desirability for an underground mine entrance. This is a pure
    /// query used by [`crate::sim::underground::UndergroundWorld::pick_mine_site`]:
    /// high, rocky and ore-bearing land scores best; water and already occupied
    /// building tiles score zero. The actual deposit is still a finite grid of
    /// cells underground, not this surface hint.
    pub fn mining_prospect_score(&self, x: f32, y: f32) -> f32 {
        let idx = self.idx_at(x, y);
        if self.biome[idx].is_water() || self.building_id[idx] != 0 {
            return 0.0;
        }
        let rock = ((self.elevation[idx] - 0.34).max(0.0) * 2.0).min(1.0);
        let ore = self.ore[idx].clamp(0.0, 1.0);
        let rugged = match self.biome[idx] {
            Biome::Mountain | Biome::SnowPeak => 0.30,
            Biome::Tundra | Biome::Taiga => 0.14,
            _ => 0.0,
        };
        (rock * 0.72 + ore * 0.85 + rugged).clamp(0.0, 2.0)
    }

    /// Apply a small, real surface subsidence after a shallow tunnel collapse.
    /// Elevation is lowered and biomass is killed in a 3x3 footprint. The
    /// biome classification is intentionally not changed mid-simulation; the
    /// lowered terrain and dead biomass are the physical consequences.
    pub fn surface_subsidence(&mut self, x: f32, y: f32, severity: f32) {
        let severity = severity.clamp(0.0, 2.0);
        if severity <= 0.0 {
            return;
        }
        let cx = x.floor() as i32;
        let cy = y.floor() as i32;
        let mut lost_biomass = 0.0_f64;
        for oy in -1..=1 {
            for ox in -1..=1 {
                let idx = self.idx_at((cx + ox) as f32, (cy + oy) as f32);
                let dist = ((ox * ox + oy * oy) as f32).sqrt();
                let drop = 0.0022 * severity / (1.0 + dist);
                self.elevation[idx] = (self.elevation[idx] - drop).max(0.28);
                if !self.biome[idx].is_water() {
                    let before = self.biomass[idx];
                    self.biomass[idx] = (before - 0.10 * severity / (1.0 + dist)).max(0.0);
                    lost_biomass += (before - self.biomass[idx]) as f64;
                }
            }
        }
        self.total_biomass = (self.total_biomass - lost_biomass).max(0.0);
    }

    pub fn footprint_blocked(&self, cx: f32, cy: f32, size: f32) -> bool {
        self.footprint_blocked_rect(crate::sim::civilization::TileRect::from_center_size(
            cx, cy, size,
        ))
    }

    /// True when any tile in `rect` already belongs to a building.
    pub fn footprint_blocked_rect(&self, rect: crate::sim::civilization::TileRect) -> bool {
        for oy in 0..rect.h as i32 {
            let ty = Self::clamp_y(rect.y + oy);
            for ox in 0..rect.w as i32 {
                let tx = Self::wrap_x(rect.x + ox);
                if self.building_id[ty * GRID_W + tx] != 0 {
                    return true;
                }
            }
        }
        false
    }

    /// Placement check: inside the map, on land, and free of other buildings.
    pub fn rect_is_buildable(&self, rect: crate::sim::civilization::TileRect) -> bool {
        if rect.y < 0 || rect.bottom() > GRID_H as i32 {
            return false;
        }
        for oy in 0..rect.h as i32 {
            let ty = Self::clamp_y(rect.y + oy);
            for ox in 0..rect.w as i32 {
                let tx = Self::wrap_x(rect.x + ox);
                let idx = ty * GRID_W + tx;
                if self.biome[idx].is_water() || self.building_id[idx] != 0 {
                    return false;
                }
            }
        }
        true
    }

    pub fn occupy_footprint(&mut self, cx: f32, cy: f32, size: f32, id: u32) {
        self.occupy_rect(
            crate::sim::civilization::TileRect::from_center_size(cx, cy, size),
            id,
        );
    }

    /// Reserve every tile of `rect` for `id`.
    pub fn occupy_rect(&mut self, rect: crate::sim::civilization::TileRect, id: u32) {
        for oy in 0..rect.h as i32 {
            let ty = Self::clamp_y(rect.y + oy);
            for ox in 0..rect.w as i32 {
                let tx = Self::wrap_x(rect.x + ox);
                self.building_id[ty * GRID_W + tx] = id;
            }
        }
    }

    /// Release all tiles of `rect` (demolition). Prefer
    /// [`Self::clear_footprint_for`] so that a stale rectangle cannot erase a
    /// neighbouring building.
    pub fn clear_footprint(&mut self, rect: crate::sim::civilization::TileRect) {
        for oy in 0..rect.h as i32 {
            let ty = Self::clamp_y(rect.y + oy);
            for ox in 0..rect.w as i32 {
                let tx = Self::wrap_x(rect.x + ox);
                self.building_id[ty * GRID_W + tx] = 0;
            }
        }
    }

    /// Release only the tiles owned by `id`.
    pub fn clear_footprint_for(&mut self, rect: crate::sim::civilization::TileRect, id: u32) {
        for oy in 0..rect.h as i32 {
            let ty = Self::clamp_y(rect.y + oy);
            for ox in 0..rect.w as i32 {
                let tx = Self::wrap_x(rect.x + ox);
                let idx = ty * GRID_W + tx;
                if self.building_id[idx] == id {
                    self.building_id[idx] = 0;
                }
            }
        }
    }

    pub fn graze_at(&mut self, x: f32, y: f32, amount: f32) -> f32 {
        let idx = self.idx_at(x, y);
        let avail = self.biomass[idx];
        let eaten = avail.min(amount);
        self.biomass[idx] = avail - eaten;
        if eaten > 0.0 {
            self.mark_chunk_dirty_at(x, y);
        }
        // Overgrazing pressure is concentrated when the soil is already dry.
        // This is a coarse stocking-pressure proxy, not a herd model, but it
        // gives a slow feedback from heavy foraging to desertification.
        let dryness = ((0.35 - self.soil_moisture[idx]) / 0.35).clamp(0.0, 1.0);
        if dryness > 0.0 {
            self.soil_fertility[idx] =
                (self.soil_fertility[idx] - eaten * 0.0014 * dryness).max(0.02);
            self.soil_moisture[idx] = (self.soil_moisture[idx] - eaten * 0.0005 * dryness).max(0.0);
        }
        eaten
    }

    pub fn wear_road_at(&mut self, x: f32, y: f32) {
        let idx = self.idx_at(x, y);
        if !self.biome[idx].is_water() && !self.river[idx] {
            self.road[idx] = self.road[idx].saturating_add(4);
            self.mark_chunk_dirty_at(x, y);
        }
    }

    /// Paint a road segment between two world points. The x axis wraps; y is
    /// clamped. Used when a physical infrastructure link is completed.
    pub fn paint_road_line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, strength: u8) {
        let mut dx = (x1 - x0).rem_euclid(GRID_W as f32);
        if dx > GRID_W as f32 * 0.5 {
            dx -= GRID_W as f32;
        }
        let dy = y1 - y0;
        let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as i32;
        for i in 0..=steps {
            let f = i as f32 / steps as f32;
            let x = (x0 + dx * f).rem_euclid(GRID_W as f32);
            let y = (y0 + dy * f).clamp(0.0, (GRID_H - 1) as f32);
            let idx = self.idx_at(x, y);
            if !self.biome[idx].is_water() || self.river[idx] {
                self.road[idx] = self.road[idx].saturating_add(strength);
            }
            self.mark_chunk_dirty_at(x, y);
        }
    }

    /// Paint utility coverage on a building tile and its immediate neighbours.
    pub fn paint_service(
        &mut self,
        x: f32,
        y: f32,
        water: u8,
        sewer: u8,
        power: u8,
        telecom: u8,
    ) {
        for (ox, oy) in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] {
            let tx = Self::wrap_x(x.round() as i32 + ox);
            let ty = Self::clamp_y(y.round() as i32 + oy);
            let idx = ty * GRID_W + tx;
            self.water_service[idx] = self.water_service[idx].max(water);
            self.sewer_service[idx] = self.sewer_service[idx].max(sewer);
            self.power_service[idx] = self.power_service[idx].max(power);
            self.telecom_service[idx] = self.telecom_service[idx].max(telecom);
        }
        self.mark_chunk_dirty_at(x, y);
    }

    pub fn service_at(&self, x: f32, y: f32) -> [u8; 4] {
        let idx = self.idx_at(x, y);
        [
            self.water_service[idx],
            self.sewer_service[idx],
            self.power_service[idx],
            self.telecom_service[idx],
        ]
    }

    pub fn render_rgba(
        &self,
        sun_day_angle: f64,
        day_night_strength: f32,
        overlay: MapOverlay,
    ) -> Vec<u8> {
        let mut out = vec![255_u8; TEX_W * TEX_H * 4];
        let sun_lon = sun_day_angle as f32;
        let dn_strength = day_night_strength.clamp(0.0, 1.0);

        out.par_chunks_mut(TEX_W * 4 * TEX_SCALE)
            .enumerate()
            .for_each(|(y, tile_rows)| {
                let row = y * GRID_W;
                let (row0, row1) = tile_rows.split_at_mut(TEX_W * 4);
                for x in 0..GRID_W {
                    let idx = row + x;
                    let b = self.biome[idx];
                    let is_river = self.river[idx];
                    let is_road = self.road[idx] >= 28;
                    let is_water = b.is_water() && !is_river;

                    let left_land = x > 0 && !self.biome[idx - 1].is_water();
                    let right_land = x + 1 < GRID_W && !self.biome[idx + 1].is_water();
                    let top_land = y > 0 && !self.biome[idx - GRID_W].is_water();
                    let bot_land = y + 1 < GRID_H && !self.biome[idx + GRID_W].is_water();

                    let base_rgb = match overlay {
                        MapOverlay::Biome => {
                            let grain = (hash3(x as i32, y as i32, 31, 0x51A7) - 0.5) * 14.0;
                            if is_river {
                                [42, (132.0 + grain * 0.4) as u8, 212]
                            } else if is_road {
                                let wear = ((self.road[idx] - 28) as f32 / 140.0).clamp(0.0, 1.0);
                                let mut c = b.base_color();
                                c[0] = lerp_u8(c[0], 162, wear * 0.85);
                                c[1] = lerp_u8(c[1], 144, wear * 0.85);
                                c[2] = lerp_u8(c[2], 116, wear * 0.85);
                                c
                            } else {
                                let mut c = b.base_color();
                                if !b.is_water() {
                                    let cap = b.carrying_capacity().max(0.01);
                                    let lush = (self.biomass[idx] / cap).clamp(0.0, 1.0);
                                    if self.temp[idx] < -3.0 && b != Biome::SnowPeak {
                                        let frost =
                                            ((-self.temp[idx] - 3.0) / 14.0).clamp(0.0, 0.75);
                                        c[0] = lerp_u8(c[0], 228, frost);
                                        c[1] = lerp_u8(c[1], 236, frost);
                                        c[2] = lerp_u8(c[2], 244, frost);
                                    } else {
                                        let shade = (0.76 + 0.28 * lush) * self.hillshade[idx];
                                        c[0] = (c[0] as f32 * shade + grain * 0.6).clamp(0.0, 255.0)
                                            as u8;
                                        c[1] = (c[1] as f32 * shade + grain * 0.85)
                                            .clamp(0.0, 255.0)
                                            as u8;
                                        c[2] = (c[2] as f32 * shade + grain * 0.5).clamp(0.0, 255.0)
                                            as u8;
                                    }
                                } else {
                                    let depth = (self.elevation[idx] / 0.44).clamp(0.42, 1.06);
                                    c[0] = (c[0] as f32 * depth + grain * 0.25).clamp(0.0, 255.0)
                                        as u8;
                                    c[1] = (c[1] as f32 * depth + grain * 0.35).clamp(0.0, 255.0)
                                        as u8;
                                    c[2] = (c[2] as f32 * depth + grain * 0.45).clamp(0.0, 255.0)
                                        as u8;
                                }
                                c
                            }
                        }
                        MapOverlay::Temperature => {
                            let t_norm = ((self.temp[idx] + 25.0) / 60.0).clamp(0.0, 1.0);
                            heat_color(t_norm)
                        }
                        MapOverlay::Biomass => {
                            if b.is_water() {
                                [16, 36, 68]
                            } else {
                                let bm = self.biomass[idx].clamp(0.0, 1.0);
                                [
                                    (35.0 + 30.0 * (1.0 - bm)) as u8,
                                    (45.0 + 195.0 * bm) as u8,
                                    (30.0 + 40.0 * bm) as u8,
                                ]
                            }
                        }
                    };

                    let light = if dn_strength > 0.01 {
                        let lon = (x as f32 / GRID_W as f32) * 2.0 * PI;
                        let solar = (lon - sun_lon).cos();
                        let raw_light = (solar * 0.52 + 0.74).clamp(0.42, 1.0);
                        1.0 - (1.0 - raw_light) * dn_strength
                    } else {
                        1.0
                    };

                    // Paint 2x2 sub-tile pixel art for sharp zoomed-in terrain detail!
                    for sy in 0..2_usize {
                        let dst_row = if sy == 0 { &mut *row0 } else { &mut *row1 };
                        let py = y * 2 + sy;
                        for sx in 0..2_usize {
                            let px = x * 2 + sx;
                            let mut rgb = base_rgb;

                            if overlay == MapOverlay::Biome {
                                let sh = ((px.wrapping_mul(37) + py.wrapping_mul(17))
                                    ^ (px.wrapping_mul(py).wrapping_mul(13)))
                                    & 31;
                                if is_water {
                                    let on_surf = (sx == 0 && left_land)
                                        || (sx == 1 && right_land)
                                        || (sy == 0 && top_land)
                                        || (sy == 1 && bot_land);
                                    if b == Biome::ShallowWater && on_surf && sh < 22 {
                                        rgb = [156, 214, 245];
                                    } else if ((px + py) & 7) == 0 && sh > 22 {
                                        rgb[1] = rgb[1].saturating_add(10);
                                        rgb[2] = rgb[2].saturating_add(16);
                                    }
                                } else if is_road {
                                    // Cobblestone pavers & seams
                                    if ((sx + sy) & 1) == 0 {
                                        rgb[0] = rgb[0].saturating_add(14);
                                        rgb[1] = rgb[1].saturating_add(12);
                                        rgb[2] = rgb[2].saturating_add(10);
                                    } else {
                                        rgb[0] = rgb[0].saturating_sub(14);
                                        rgb[1] = rgb[1].saturating_sub(14);
                                        rgb[2] = rgb[2].saturating_sub(12);
                                    }
                                } else if is_river {
                                    if sh < 8 {
                                        rgb = [88, 174, 238];
                                    }
                                } else {
                                    match b {
                                        Biome::Grassland => {
                                            if sh < 6 {
                                                rgb[1] = rgb[1].saturating_add(12);
                                            } else if sh > 27 && self.biomass[idx] > 0.6 {
                                                rgb = [
                                                    rgb[0].saturating_add(40),
                                                    rgb[1].saturating_add(24),
                                                    rgb[2],
                                                ];
                                            } else if ((sx ^ sy) & 1) == 1 {
                                                rgb[1] = rgb[1].saturating_sub(6);
                                            }
                                        }
                                        Biome::Forest | Biome::Taiga => {
                                            if sh < 8 {
                                                rgb[1] = rgb[1].saturating_add(10);
                                            } else if sh > 24 {
                                                rgb[0] = rgb[0].saturating_sub(8);
                                                rgb[1] = rgb[1].saturating_sub(10);
                                            }
                                        }
                                        Biome::Desert | Biome::Beach => {
                                            if ((px + py) % 3) == 0 {
                                                rgb[0] = rgb[0].saturating_add(10);
                                                rgb[1] = rgb[1].saturating_add(8);
                                            } else {
                                                rgb[0] = rgb[0].saturating_sub(7);
                                                rgb[1] = rgb[1].saturating_sub(6);
                                            }
                                        }
                                        Biome::Savanna => {
                                            if sh < 9 {
                                                rgb[0] = rgb[0].saturating_add(14);
                                                rgb[1] = rgb[1].saturating_add(10);
                                            }
                                        }
                                        Biome::Mountain | Biome::SnowPeak => {
                                            if self.ore[idx] > 0.56 && sh < 4 {
                                                rgb = [224, 192, 98]; // Ore vein sparkle!
                                            } else if sx == 0 && sy == 0 {
                                                rgb[0] = rgb[0].saturating_add(10);
                                                rgb[1] = rgb[1].saturating_add(10);
                                                rgb[2] = rgb[2].saturating_add(10);
                                            } else if sx == 1 && sy == 1 {
                                                rgb[0] = rgb[0].saturating_sub(10);
                                                rgb[1] = rgb[1].saturating_sub(10);
                                                rgb[2] = rgb[2].saturating_sub(10);
                                            }
                                        }
                                        _ => {
                                            if (sx ^ sy) == 0 {
                                                rgb[1] = rgb[1].saturating_add(5);
                                            }
                                        }
                                    }
                                }
                            }

                            let p = px * 4;
                            dst_row[p] = (rgb[0] as f32 * light) as u8;
                            dst_row[p + 1] = (rgb[1] as f32 * light) as u8;
                            dst_row[p + 2] = (rgb[2] as f32 * light) as u8;
                            dst_row[p + 3] = 255;
                        }
                    }
                }
            });
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffworldKind {
    Moon,
    Mars,
}

/// Explorable 2D surface map for Moon & Mars colonies (with live terraforming!).
pub struct OffworldMap {
    pub kind: OffworldKind,
    pub elevation: Vec<f32>,
    pub hillshade: Vec<f32>,
}

impl OffworldMap {
    pub fn generate(seed: u64, kind: OffworldKind) -> Self {
        let len = OFFWORLD_W * OFFWORLD_H;
        let mut elevation = vec![0.5; len];
        let s = seed
            ^ if kind == OffworldKind::Moon {
                0x1100_4433
            } else {
                0x4A55_9911
            };

        for y in 0..OFFWORLD_H {
            let lat = (y as f32 / (OFFWORLD_H - 1) as f32) * 2.0 - 1.0;
            for x in 0..OFFWORLD_W {
                let angle = (x as f32 / OFFWORLD_W as f32) * 2.0 * PI;
                let nx = angle.cos() * 2.2;
                let nz = angle.sin() * 2.2;
                let ny = lat * 2.2;
                let base = fbm3(nx, ny, nz, s, 4);
                let craters = fbm3(nx * 5.0, ny * 5.0, nz * 5.0, s ^ 0x777, 2);
                elevation[y * OFFWORLD_W + x] = (base * 0.72 + craters * 0.28).clamp(0.0, 1.0);
            }
        }

        // Stamp circular crater rims
        for c in 0..28 {
            let cx = (hash3(c, 1, 2, s) * OFFWORLD_W as f32) as i32;
            let cy = (15.0 + hash3(c, 3, 4, s) * (OFFWORLD_H - 30) as f32) as i32;
            let r = (5.0 + hash3(c, 5, 6, s) * 14.0) as i32;
            for oy in -r..=r {
                let ty = (cy + oy).clamp(1, OFFWORLD_H as i32 - 2) as usize;
                for ox in -r..=r {
                    let d = ((ox * ox + oy * oy) as f32).sqrt();
                    if d <= r as f32 {
                        let tx = (cx + ox).rem_euclid(OFFWORLD_W as i32) as usize;
                        let idx = ty * OFFWORLD_W + tx;
                        let norm_d = d / r as f32;
                        if norm_d > 0.78 {
                            elevation[idx] = (elevation[idx] + 0.14).min(1.0);
                        } else {
                            elevation[idx] = (elevation[idx] - 0.16 * (1.0 - norm_d)).max(0.0);
                        }
                    }
                }
            }
        }

        let mut hillshade = vec![1.0_f32; len];
        for y in 1..(OFFWORLD_H - 1) {
            for x in 0..OFFWORLD_W {
                let xl = (x as i32 - 1).rem_euclid(OFFWORLD_W as i32) as usize;
                let xr = (x as i32 + 1).rem_euclid(OFFWORLD_W as i32) as usize;
                let dx = elevation[y * OFFWORLD_W + xr] - elevation[y * OFFWORLD_W + xl];
                let dy = elevation[(y + 1) * OFFWORLD_W + x] - elevation[(y - 1) * OFFWORLD_W + x];
                hillshade[y * OFFWORLD_W + x] = (1.0 - (dx + dy) * 3.0).clamp(0.62, 1.28);
            }
        }

        Self {
            kind,
            elevation,
            hillshade,
        }
    }

    pub fn render_rgba(&self, terraforming: f32) -> Vec<u8> {
        let mut out = vec![255_u8; OFFWORLD_TEX_W * OFFWORLD_TEX_H * 4];
        let tf = terraforming.clamp(0.0, 1.0);

        for y in 0..OFFWORLD_H {
            let lat = ((y as f32 / (OFFWORLD_H - 1) as f32) * 2.0 - 1.0).abs();
            for x in 0..OFFWORLD_W {
                let idx = y * OFFWORLD_W + x;
                let e = self.elevation[idx];
                let shade = self.hillshade[idx];
                let grain = (hash3(x as i32, y as i32, 9, 0x999) - 0.5) * 14.0;

                let mut base = match self.kind {
                    OffworldKind::Moon => {
                        let b = if e < 0.36 {
                            [110, 114, 124]
                        } else {
                            [174, 178, 188]
                        };
                        if tf > 0.15 && e > 0.38 && e < 0.55 {
                            let k = ((tf - 0.15) * 0.7).clamp(0.0, 0.65);
                            [
                                lerp_u8(b[0], 78, k),
                                lerp_u8(b[1], 162, k),
                                lerp_u8(b[2], 96, k),
                            ]
                        } else {
                            b
                        }
                    }
                    OffworldKind::Mars => {
                        if lat > 0.86 - tf * 0.08 {
                            [234, 240, 246]
                        } else if tf > 0.12 && e < 0.34 + tf * 0.14 {
                            [38, 118, 186]
                        } else if tf > 0.20 && e < 0.55 + tf * 0.15 {
                            let g = ((tf - 0.20) * 1.3).clamp(0.0, 1.0);
                            [lerp_u8(194, 72, g), lerp_u8(94, 162, g), lerp_u8(56, 68, g)]
                        } else if e > 0.70 {
                            [146, 72, 48]
                        } else {
                            [204, 102, 62]
                        }
                    }
                };

                base[0] = (base[0] as f32 * shade + grain).clamp(0.0, 255.0) as u8;
                base[1] = (base[1] as f32 * shade + grain).clamp(0.0, 255.0) as u8;
                base[2] = (base[2] as f32 * shade + grain).clamp(0.0, 255.0) as u8;

                for sy in 0..2_usize {
                    let py = y * 2 + sy;
                    for sx in 0..2_usize {
                        let px = x * 2 + sx;
                        let sh = ((px * 29 + py * 41) ^ (px * py)) & 15;
                        let mut rgb = base;
                        if sh < 3 {
                            rgb[0] = rgb[0].saturating_add(7);
                            rgb[1] = rgb[1].saturating_add(7);
                            rgb[2] = rgb[2].saturating_add(7);
                        } else if sh > 12 {
                            rgb[0] = rgb[0].saturating_sub(7);
                            rgb[1] = rgb[1].saturating_sub(7);
                            rgb[2] = rgb[2].saturating_sub(7);
                        }
                        let p = (py * OFFWORLD_TEX_W + px) * 4;
                        out[p] = rgb[0];
                        out[p + 1] = rgb[1];
                        out[p + 2] = rgb[2];
                        out[p + 3] = 255;
                    }
                }
            }
        }
        out
    }
}

/// Approximate water-holding capacity of the top soil for a tile.
/// Rivers and forests hold more; deserts, rock and snow hold less.
pub fn soil_capacity(biome: Biome, river: bool) -> f32 {
    let base: f32 = match biome {
        Biome::DeepOcean | Biome::ShallowWater | Biome::SnowPeak => 0.0,
        Biome::Mountain => 0.30,
        Biome::Desert => 0.34,
        Biome::Beach => 0.40,
        Biome::Tundra => 0.52,
        Biome::Savanna => 0.58,
        Biome::Taiga => 0.76,
        Biome::Grassland => 0.72,
        Biome::Forest => 0.88,
    };
    if river {
        (base + 0.14).min(1.0)
    } else {
        base
    }
}

pub(crate) fn classify_biome(elev: f32, moist: f32, temp: f32) -> Biome {
    if elev < 0.36 {
        Biome::DeepOcean
    } else if elev < 0.44 {
        Biome::ShallowWater
    } else if elev < 0.462 {
        Biome::Beach
    } else if elev > 0.80 || (elev > 0.72 && temp < -4.0) {
        Biome::SnowPeak
    } else if elev > 0.69 {
        Biome::Mountain
    } else if temp < -6.0 {
        Biome::Tundra
    } else if temp < 5.0 {
        if moist > 0.44 {
            Biome::Taiga
        } else {
            Biome::Tundra
        }
    } else if temp > 21.0 && moist < 0.38 {
        Biome::Desert
    } else if moist < 0.48 {
        if temp > 18.0 {
            Biome::Savanna
        } else {
            Biome::Grassland
        }
    } else if moist < 0.62 {
        Biome::Grassland
    } else {
        Biome::Forest
    }
}

#[inline]
pub(crate) fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    (a as f32 + (b as f32 - a as f32) * t).clamp(0.0, 255.0) as u8
}

fn heat_color(t: f32) -> [u8; 3] {
    if t < 0.33 {
        let k = t / 0.33;
        [30, (80.0 + 140.0 * k) as u8, 220]
    } else if t < 0.66 {
        let k = (t - 0.33) / 0.33;
        [(40.0 + 200.0 * k) as u8, 220, (220.0 * (1.0 - k)) as u8]
    } else {
        let k = (t - 0.66) / 0.34;
        [240, (220.0 * (1.0 - k)) as u8, 30]
    }
}

pub(crate) fn fbm3(x: f32, y: f32, z: f32, seed: u64, octaves: usize) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for oct in 0..octaves {
        sum += value_noise3(
            x * freq,
            y * freq,
            z * freq,
            seed.wrapping_add((oct as u64) * 1013),
        ) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.05;
    }
    sum / norm
}

fn value_noise3(x: f32, y: f32, z: f32, seed: u64) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let zi = z.floor() as i32;

    let xf = smooth(x - xi as f32);
    let yf = smooth(y - yi as f32);
    let zf = smooth(z - zi as f32);

    let c000 = hash3(xi, yi, zi, seed);
    let c100 = hash3(xi + 1, yi, zi, seed);
    let c010 = hash3(xi, yi + 1, zi, seed);
    let c110 = hash3(xi + 1, yi + 1, zi, seed);
    let c001 = hash3(xi, yi, zi + 1, seed);
    let c101 = hash3(xi + 1, yi, zi + 1, seed);
    let c011 = hash3(xi, yi + 1, zi + 1, seed);
    let c111 = hash3(xi + 1, yi + 1, zi + 1, seed);

    let x00 = c000 + (c100 - c000) * xf;
    let x10 = c010 + (c110 - c010) * xf;
    let x01 = c001 + (c101 - c001) * xf;
    let x11 = c011 + (c111 - c011) * xf;

    let y0 = x00 + (x10 - x00) * yf;
    let y1 = x01 + (x11 - x01) * yf;

    y0 + (y1 - y0) * zf
}

#[inline]
fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub(crate) fn hash3(x: i32, y: i32, z: i32, seed: u64) -> f32 {
    let mut h = seed
        ^ (x as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (z as i64 as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    ((h >> 40) as f32) / ((1u64 << 24) as f32)
}
