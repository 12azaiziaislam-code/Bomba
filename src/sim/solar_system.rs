use glam::DVec2;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyKind {
    Star,
    Terrestrial,
    GasGiant,
    Moon,
}

#[derive(Clone, Debug)]
pub struct CelestialBody {
    pub name: &'static str,
    pub kind: BodyKind,
    pub parent_id: Option<usize>,
    /// Visual orbital radius in miniature solar-system units (AU-scaled for 2D clarity)
    pub orbit_radius: f64,
    /// Orbital period in Earth days (0.0 for Sun)
    pub orbital_period_days: f64,
    /// Current orbital angle in radians
    pub angle: f64,
    /// Display radius in solar-system units
    pub visual_radius: f64,
    /// Surface gravity relative to Earth (g)
    pub gravity_g: f32,
    /// Mean surface temperature in Celsius
    pub mean_temp_c: f32,
    /// Habitability index 0.0..1.0
    pub habitability: f32,
    /// Real semi-major axis in astronomical units (Moon: distance from Earth).
    pub semi_major_au: f64,
    /// Real mean radius in kilometres.
    pub radius_km: f32,
    /// Real mass in Earth masses.
    pub mass_earth: f32,
    /// Surface pressure in bar (0.0 for vacuum worlds).
    pub surface_pressure_bar: f32,
    /// Whether a solid or cloud-deck surface exists for a lander.
    pub has_surface: bool,
    /// RGB color for 2D rendering
    pub color: [u8; 3],
    pub has_rings: bool,
    pub atmosphere: &'static str,
    /// Computed 2D position in solar-system space
    pub pos: DVec2,
}

#[derive(Clone, Debug)]
pub struct Asteroid {
    pub orbit_radius: f64,
    pub angle: f64,
    pub angular_speed: f64,
    pub size: f32,
}

pub struct SolarSystem {
    pub bodies: Vec<CelestialBody>,
    pub asteroids: Vec<Asteroid>,
    pub earth_index: usize,
    /// Earth rotation angle in radians (0..TAU per day)
    pub earth_day_angle: f64,
    /// Seasonal tilt factor -1.0..1.0 based on Earth orbital angle
    pub earth_season_factor: f32,
}

impl CelestialBody {
    /// Approximate escape velocity in km/s from real mass and radius.
    pub fn escape_velocity_kms(&self) -> f32 {
        let radius_ratio = (self.radius_km / 6371.0).max(0.01);
        (11.186 * (self.mass_earth / radius_ratio).max(0.0).sqrt()).clamp(0.0, 90.0)
    }

    pub fn is_landable(&self) -> bool {
        matches!(
            self.kind,
            BodyKind::Terrestrial | BodyKind::Moon | BodyKind::GasGiant
        )
    }
}

impl SolarSystem {
    pub fn body_index(&self, name: &str) -> Option<usize> {
        self.bodies.iter().position(|b| b.name == name)
    }

    pub fn new(seed: u64) -> Self {
        let bodies = vec![
            CelestialBody {
                name: "Sun",
                kind: BodyKind::Star,
                parent_id: None,
                orbit_radius: 0.0,
                orbital_period_days: 0.0,
                angle: 0.0,
                visual_radius: 0.24,
                gravity_g: 27.9,
                mean_temp_c: 5500.0,
                habitability: 0.0,
                semi_major_au: 0.0,
                radius_km: 696_340.0,
                mass_earth: 332_946.0,
                surface_pressure_bar: 0.0,
                has_surface: false,
                color: [255, 210, 75],
                has_rings: false,
                atmosphere: "Plasma (H/He)",
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Mercury",
                kind: BodyKind::Terrestrial,
                parent_id: Some(0),
                orbit_radius: 0.55,
                orbital_period_days: 87.97,
                angle: 0.6,
                visual_radius: 0.042,
                gravity_g: 0.38,
                mean_temp_c: 167.0,
                habitability: 0.02,
                semi_major_au: 0.387,
                radius_km: 2_439.7,
                mass_earth: 0.055,
                surface_pressure_bar: 0.0,
                has_surface: true,
                color: [168, 160, 152],
                has_rings: false,
                atmosphere: "Exosphere (Trace)",
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Venus",
                kind: BodyKind::Terrestrial,
                parent_id: Some(0),
                orbit_radius: 0.88,
                orbital_period_days: 224.7,
                angle: 2.3,
                visual_radius: 0.068,
                gravity_g: 0.90,
                mean_temp_c: 464.0,
                habitability: 0.04,
                semi_major_au: 0.723,
                radius_km: 6_051.8,
                mass_earth: 0.815,
                surface_pressure_bar: 92.0,
                has_surface: true,
                color: [228, 186, 118],
                has_rings: false,
                atmosphere: "Dense CO2 (92 bar)",
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Earth",
                kind: BodyKind::Terrestrial,
                parent_id: Some(0),
                orbit_radius: 1.32,
                orbital_period_days: 365.25,
                angle: 0.0,
                visual_radius: 0.082,
                gravity_g: 1.00,
                mean_temp_c: 15.0,
                habitability: 1.00,
                semi_major_au: 1.0,
                radius_km: 6_371.0,
                mass_earth: 1.0,
                surface_pressure_bar: 1.013,
                has_surface: true,
                color: [68, 148, 232],
                has_rings: false,
                atmosphere: "N2 78% / O2 21%",
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Moon",
                kind: BodyKind::Moon,
                parent_id: Some(3),
                orbit_radius: 0.165,
                orbital_period_days: 27.32,
                angle: 1.1,
                visual_radius: 0.026,
                gravity_g: 0.165,
                mean_temp_c: -20.0,
                habitability: 0.12,
                semi_major_au: 0.00257,
                radius_km: 1_737.4,
                mass_earth: 0.0123,
                surface_pressure_bar: 0.0,
                has_surface: true,
                color: [200, 202, 206],
                has_rings: false,
                atmosphere: "None (Vacuum)",
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Mars",
                kind: BodyKind::Terrestrial,
                parent_id: Some(0),
                orbit_radius: 1.85,
                orbital_period_days: 686.98,
                angle: 4.1,
                visual_radius: 0.058,
                gravity_g: 0.38,
                mean_temp_c: -63.0,
                habitability: 0.32,
                semi_major_au: 1.524,
                radius_km: 3_389.5,
                mass_earth: 0.107,
                surface_pressure_bar: 0.006,
                has_surface: true,
                color: [212, 102, 68],
                has_rings: false,
                atmosphere: "Thin CO2 (0.006 bar)",
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Jupiter",
                kind: BodyKind::GasGiant,
                parent_id: Some(0),
                orbit_radius: 2.85,
                orbital_period_days: 4332.6,
                angle: 5.2,
                visual_radius: 0.155,
                gravity_g: 2.53,
                mean_temp_c: -110.0,
                habitability: 0.01,
                semi_major_au: 5.203,
                radius_km: 69_911.0,
                mass_earth: 317.8,
                surface_pressure_bar: 1000.0,
                has_surface: false,
                color: [216, 178, 136],
                has_rings: false,
                atmosphere: "H2 / He Gas Giant",
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Saturn",
                kind: BodyKind::GasGiant,
                parent_id: Some(0),
                orbit_radius: 3.75,
                orbital_period_days: 10759.0,
                angle: 1.85,
                visual_radius: 0.130,
                gravity_g: 1.06,
                mean_temp_c: -140.0,
                habitability: 0.01,
                semi_major_au: 9.537,
                radius_km: 58_232.0,
                mass_earth: 95.2,
                surface_pressure_bar: 1000.0,
                has_surface: false,
                color: [228, 208, 158],
                has_rings: true,
                atmosphere: "H2 / He + Ice Rings",
                pos: DVec2::ZERO,
            },
        ];

        let mut rng = StdRng::seed_from_u64(seed ^ 0xA57E_201D);
        let mut asteroids = Vec::with_capacity(260);
        for _ in 0..260 {
            let r = rng.gen_range(2.14..2.46);
            let angle = rng.gen_range(0.0..TAU);
            // Kepler-like angular speed scaled relative to Earth (365.25 days at 1.32)
            let period = 365.25 * (r / 1.32_f64).powf(1.5);
            asteroids.push(Asteroid {
                orbit_radius: r,
                angle,
                angular_speed: TAU / period,
                size: rng.gen_range(0.8..2.2),
            });
        }

        let mut sys = Self {
            bodies,
            asteroids,
            earth_index: 3,
            earth_day_angle: 0.0,
            earth_season_factor: 0.0,
        };
        sys.update_positions();
        sys
    }

    pub fn step(&mut self, dt_days: f64) {
        if dt_days <= 0.0 {
            return;
        }
        for body in &mut self.bodies {
            if body.orbital_period_days > 0.0 {
                body.angle =
                    (body.angle + (TAU / body.orbital_period_days) * dt_days).rem_euclid(TAU);
            }
        }
        for ast in &mut self.asteroids {
            ast.angle = (ast.angle + ast.angular_speed * dt_days).rem_euclid(TAU);
        }
        self.earth_day_angle = (self.earth_day_angle + TAU * dt_days).rem_euclid(TAU);
        self.update_positions();
    }

    fn update_positions(&mut self) {
        // Compute parent-child positions (Sun is index 0, planets orbit Sun, Moon orbits Earth)
        let mut positions = vec![DVec2::ZERO; self.bodies.len()];
        for i in 0..self.bodies.len() {
            let b = &self.bodies[i];
            let base = match b.parent_id {
                Some(pid) => positions[pid],
                None => DVec2::ZERO,
            };
            positions[i] = base + DVec2::new(b.angle.cos(), b.angle.sin()) * b.orbit_radius;
        }
        for (i, pos) in positions.into_iter().enumerate() {
            self.bodies[i].pos = pos;
        }
        let earth_angle = self.bodies[self.earth_index].angle;
        self.earth_season_factor = earth_angle.sin() as f32;
    }

    pub fn earth_pos(&self) -> DVec2 {
        self.bodies[self.earth_index].pos
    }
}
