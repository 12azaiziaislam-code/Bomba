use glam::DVec2;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::f64::consts::TAU;

/// Visual scale used to compress the enormous spread of real orbital radii
/// into a readable 2D system. Bodies are placed at `semi_major_au^ORBIT_EXP`
/// (in display units) so ordering is preserved and inner worlds stay legible.
const ORBIT_EXP: f64 = 0.563;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyKind {
    Star,
    Terrestrial,
    GasGiant,
    Moon,
    /// A diffuse belt of minor bodies. It has no solid ground but can host
    /// mining outposts anchored to the largest members.
    AsteroidBelt,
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
    /// Current orbital angle in radians (true anomaly for the ellipse)
    pub angle: f64,
    /// Mean anomaly in radians. This advances uniformly; the true anomaly above
    /// is derived from it through Kepler's equation, so bodies genuinely speed
    /// up near perihelion instead of sweeping equal angles.
    pub mean_anomaly: f64,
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
    /// Nominal albedo-tinted body colour for 2D rendering.
    pub color: [u8; 3],
    /// Axial tilt in degrees; used for the axis hint and seasonal reading.
    pub axial_tilt_deg: f32,
    /// Orbital eccentricity (0 = circular). Small values give subtle ellipses.
    pub eccentricity: f64,
    pub has_rings: bool,
    pub atmosphere: &'static str,
    /// Computed 2D position in solar-system space
    pub pos: DVec2,
}

impl CelestialBody {
    /// Visual orbital radius for a true anomaly, following the display ellipse.
    pub fn visual_radius_at(&self, angle: f64) -> f64 {
        if self.eccentricity <= 0.0 {
            return self.orbit_radius;
        }
        let e = self.eccentricity.clamp(0.0, 0.95);
        self.orbit_radius * (1.0 - e * e) / (1.0 + e * angle.cos())
    }

    /// Axis direction in screen space, for a body seen near-edge-on. Returns a
    /// unit vector tilted by the axial obliquity from the screen vertical.
    pub fn axis_hint(&self) -> (f32, f32) {
        let a = self.axial_tilt_deg.to_radians();
        (-a.sin(), -a.cos())
    }

    /// Mean angular rate (radians per day). Uniform; the instantaneous rate
    /// varies with true anomaly through Kepler's second law.
    pub fn mean_motion(&self) -> f64 {
        if self.orbital_period_days > 0.0 {
            TAU / self.orbital_period_days
        } else {
            0.0
        }
    }

    /// Instantaneous angular speed at a true anomaly (rad/day). Bodies sweep
    /// area at a constant rate, so perihelion passages are genuinely faster.
    pub fn angular_speed_at_true_anomaly(&self, true_anomaly: f64) -> f64 {
        let e = self.eccentricity.clamp(0.0, 0.95);
        let denom = (1.0 - e * e).powf(1.5).max(1e-9);
        let factor = (1.0 + e * true_anomaly.cos()).powi(2) / denom;
        self.mean_motion() * factor
    }

    /// Orbital period (days) implied by the mean motion, if any.
    pub fn period_days(&self) -> f64 {
        if self.mean_motion() > 0.0 {
            TAU / self.mean_motion()
        } else {
            0.0
        }
    }
}

/// Solve Kepler's equation `M = E - e sin E` for the eccentric anomaly.
/// Newton converges quickly for the small eccentricities in the solar system.
pub fn eccentric_anomaly_from_mean(mean_anomaly: f64, eccentricity: f64) -> f64 {
    let m = mean_anomaly.rem_euclid(TAU);
    let e = eccentricity.clamp(0.0, 0.95);
    if e <= 1e-9 {
        return m;
    }
    let mut ecc = if e < 0.8 { m } else { PI_F64 };
    for _ in 0..12 {
        let f = ecc - e * ecc.sin() - m;
        let d = 1.0 - e * ecc.cos();
        if d.abs() < 1e-12 {
            break;
        }
        let step = f / d;
        ecc -= step;
        if step.abs() < 1e-13 {
            break;
        }
    }
    ecc.rem_euclid(TAU)
}

/// True anomaly for a mean anomaly, via the eccentric anomaly.
pub fn true_anomaly_from_mean(mean_anomaly: f64, eccentricity: f64) -> f64 {
    let e = eccentricity.clamp(0.0, 0.95);
    let ecc = eccentric_anomaly_from_mean(mean_anomaly, e);
    let nu = 2.0
        * (((1.0 + e).sqrt() * (ecc * 0.5).sin())
            .atan2((1.0 - e).max(0.0).sqrt() * (ecc * 0.5).cos()));
    nu.rem_euclid(TAU)
}

/// Mean anomaly that corresponds to a given true anomaly.
pub fn mean_anomaly_from_true(true_anomaly: f64, eccentricity: f64) -> f64 {
    let e = eccentricity.clamp(0.0, 0.95);
    if e <= 1e-9 {
        return true_anomaly.rem_euclid(TAU);
    }
    let half = true_anomaly * 0.5;
    let ecc = 2.0
        * (((1.0 - e).max(0.0).sqrt() * half.sin())
            .atan2((1.0 + e).sqrt() * half.cos()));
    (ecc - e * ecc.sin()).rem_euclid(TAU)
}

const PI_F64: f64 = std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct Asteroid {
    pub orbit_radius: f64,
    pub angle: f64,
    pub angular_speed: f64,
    pub size: f32,
}

/// A purely visual moon of a gas giant. Real moons for Jupiter and Saturn are
/// too small to model as full landable bodies, so they get lightweight,
/// deterministic orbits that enrich the solar view.
#[derive(Clone, Debug)]
pub struct Satellite {
    pub name: &'static str,
    pub parent_id: usize,
    pub orbit_radius: f64,
    pub orbital_period_days: f64,
    pub angle: f64,
    pub visual_radius: f64,
    pub color: [u8; 3],
    pub pos: DVec2,
}

pub struct SolarSystem {
    pub bodies: Vec<CelestialBody>,
    pub asteroids: Vec<Asteroid>,
    pub satellites: Vec<Satellite>,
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

    /// Solid ground under a lander. Gas giants have no surface to land on and
    /// the asteroid belt is a swarm rather than a single world.
    pub fn is_landable(&self) -> bool {
        matches!(self.kind, BodyKind::Terrestrial | BodyKind::Moon)
    }

    /// Gas giants support floating aerostat / cloud-city colonies.
    pub fn supports_aerostat(&self) -> bool {
        self.kind == BodyKind::GasGiant
    }

    /// The asteroid belt supports anchored mining outposts.
    pub fn supports_mining_outpost(&self) -> bool {
        self.kind == BodyKind::AsteroidBelt
    }

    /// Any destination that can host a permanent settlement, however exotic.
    pub fn can_host_colony(&self) -> bool {
        self.is_landable() || self.supports_aerostat() || self.supports_mining_outpost()
    }
}

fn orbit_radius_for(au: f64) -> f64 {
    au.max(0.0).powf(ORBIT_EXP)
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
                // The Sun is ~109 Earth radii; log-compressed so Mercury stays clear.
                visual_radius: 0.26,
                gravity_g: 27.9,
                mean_temp_c: 5500.0,
                habitability: 0.0,
                semi_major_au: 0.0,
                radius_km: 696_340.0,
                mass_earth: 332_946.0,
                surface_pressure_bar: 0.0,
                has_surface: false,
                color: [255, 212, 96],
                axial_tilt_deg: 7.25,
                eccentricity: 0.0,
                has_rings: false,
                atmosphere: "Plasma (H/He)",
                mean_anomaly: 0.0,
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Mercury",
                kind: BodyKind::Terrestrial,
                parent_id: Some(0),
                orbit_radius: orbit_radius_for(0.387),
                orbital_period_days: 87.97,
                angle: 0.6,
                visual_radius: 0.040,
                gravity_g: 0.38,
                mean_temp_c: 167.0,
                habitability: 0.02,
                semi_major_au: 0.387,
                radius_km: 2_439.7,
                mass_earth: 0.055,
                surface_pressure_bar: 0.0,
                has_surface: true,
                color: [158, 150, 140],
                axial_tilt_deg: 0.03,
                eccentricity: 0.2056,
                has_rings: false,
                atmosphere: "Exosphere (Trace)",
                mean_anomaly: 0.0,
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Venus",
                kind: BodyKind::Terrestrial,
                parent_id: Some(0),
                orbit_radius: orbit_radius_for(0.723),
                orbital_period_days: 224.7,
                angle: 2.3,
                visual_radius: 0.066,
                gravity_g: 0.90,
                mean_temp_c: 464.0,
                habitability: 0.04,
                semi_major_au: 0.723,
                radius_km: 6_051.8,
                mass_earth: 0.815,
                surface_pressure_bar: 92.0,
                has_surface: true,
                color: [232, 202, 146],
                axial_tilt_deg: 177.4,
                eccentricity: 0.0068,
                has_rings: false,
                atmosphere: "Dense CO2 (92 bar)",
                mean_anomaly: 0.0,
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Earth",
                kind: BodyKind::Terrestrial,
                parent_id: Some(0),
                orbit_radius: orbit_radius_for(1.0),
                orbital_period_days: 365.25,
                angle: 0.0,
                visual_radius: 0.078,
                gravity_g: 1.00,
                mean_temp_c: 15.0,
                habitability: 1.00,
                semi_major_au: 1.0,
                radius_km: 6_371.0,
                mass_earth: 1.0,
                surface_pressure_bar: 1.013,
                has_surface: true,
                color: [64, 126, 208],
                axial_tilt_deg: 23.44,
                eccentricity: 0.0167,
                has_rings: false,
                atmosphere: "N2 78% / O2 21%",
                mean_anomaly: 0.0,
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Moon",
                kind: BodyKind::Moon,
                parent_id: Some(3),
                // Real lunar distance is far outside a readable planet size, so
                // the moon orbits just clear of Earth's disc.
                orbit_radius: 0.16,
                orbital_period_days: 27.32,
                angle: 1.1,
                visual_radius: 0.024,
                gravity_g: 0.165,
                mean_temp_c: -20.0,
                habitability: 0.12,
                semi_major_au: 0.00257,
                radius_km: 1_737.4,
                mass_earth: 0.0123,
                surface_pressure_bar: 0.0,
                has_surface: true,
                color: [194, 196, 200],
                axial_tilt_deg: 6.68,
                eccentricity: 0.0549,
                has_rings: false,
                atmosphere: "None (Vacuum)",
                mean_anomaly: 0.0,
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Mars",
                kind: BodyKind::Terrestrial,
                parent_id: Some(0),
                orbit_radius: orbit_radius_for(1.524),
                orbital_period_days: 686.98,
                angle: 4.1,
                visual_radius: 0.052,
                gravity_g: 0.38,
                mean_temp_c: -63.0,
                habitability: 0.32,
                semi_major_au: 1.524,
                radius_km: 3_389.5,
                mass_earth: 0.107,
                surface_pressure_bar: 0.006,
                has_surface: true,
                color: [196, 108, 70],
                axial_tilt_deg: 25.19,
                eccentricity: 0.0934,
                has_rings: false,
                atmosphere: "Thin CO2 (0.006 bar)",
                mean_anomaly: 0.0,
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Jupiter",
                kind: BodyKind::GasGiant,
                parent_id: Some(0),
                orbit_radius: orbit_radius_for(5.203),
                orbital_period_days: 4332.6,
                angle: 5.2,
                visual_radius: 0.178,
                gravity_g: 2.53,
                mean_temp_c: -110.0,
                habitability: 0.01,
                semi_major_au: 5.203,
                radius_km: 69_911.0,
                mass_earth: 317.8,
                surface_pressure_bar: 1000.0,
                has_surface: false,
                color: [214, 180, 140],
                axial_tilt_deg: 3.13,
                eccentricity: 0.0489,
                has_rings: false,
                atmosphere: "H2 / He Gas Giant",
                mean_anomaly: 0.0,
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Saturn",
                kind: BodyKind::GasGiant,
                parent_id: Some(0),
                orbit_radius: orbit_radius_for(9.537),
                orbital_period_days: 10759.0,
                angle: 1.85,
                visual_radius: 0.152,
                gravity_g: 1.06,
                mean_temp_c: -140.0,
                habitability: 0.01,
                semi_major_au: 9.537,
                radius_km: 58_232.0,
                mass_earth: 95.2,
                surface_pressure_bar: 1000.0,
                has_surface: false,
                color: [230, 210, 164],
                axial_tilt_deg: 26.73,
                eccentricity: 0.0565,
                has_rings: true,
                atmosphere: "H2 / He + Ice Rings",
                mean_anomaly: 0.0,
                pos: DVec2::ZERO,
            },
            // The major icy/rocky moons are first-class bodies: they have real
            // solid surfaces and can host surface colonies. Their display orbit
            // is exaggerated so they clear the gas-giant disc.
            CelestialBody {
                name: "Io",
                kind: BodyKind::Moon,
                parent_id: Some(6),
                orbit_radius: 0.30,
                orbital_period_days: 1.769,
                angle: 0.7,
                visual_radius: 0.016,
                gravity_g: 0.183,
                mean_temp_c: -143.0,
                habitability: 0.03,
                semi_major_au: 0.00282,
                radius_km: 1_821.6,
                mass_earth: 0.0150,
                surface_pressure_bar: 0.0,
                has_surface: true,
                color: [226, 208, 116],
                axial_tilt_deg: 0.0,
                eccentricity: 0.0041,
                has_rings: false,
                atmosphere: "Thin SO2 (Trace)",
                mean_anomaly: 0.0,
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Europa",
                kind: BodyKind::Moon,
                parent_id: Some(6),
                orbit_radius: 0.365,
                orbital_period_days: 3.551,
                angle: 2.1,
                visual_radius: 0.014,
                gravity_g: 0.134,
                mean_temp_c: -160.0,
                habitability: 0.05,
                semi_major_au: 0.00449,
                radius_km: 1_560.8,
                mass_earth: 0.0080,
                surface_pressure_bar: 0.0,
                has_surface: true,
                color: [222, 232, 244],
                axial_tilt_deg: 0.1,
                eccentricity: 0.0090,
                has_rings: false,
                atmosphere: "Trace O2 (Vacuum)",
                mean_anomaly: 0.0,
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Ganymede",
                kind: BodyKind::Moon,
                parent_id: Some(6),
                orbit_radius: 0.44,
                orbital_period_days: 7.155,
                angle: 3.9,
                visual_radius: 0.018,
                gravity_g: 0.146,
                mean_temp_c: -163.0,
                habitability: 0.05,
                semi_major_au: 0.00716,
                radius_km: 2_634.1,
                mass_earth: 0.0248,
                surface_pressure_bar: 0.0,
                has_surface: true,
                color: [158, 146, 130],
                axial_tilt_deg: 0.33,
                eccentricity: 0.0013,
                has_rings: false,
                atmosphere: "Trace O2 (Vacuum)",
                mean_anomaly: 0.0,
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Callisto",
                kind: BodyKind::Moon,
                parent_id: Some(6),
                orbit_radius: 0.52,
                orbital_period_days: 16.689,
                angle: 5.1,
                visual_radius: 0.017,
                gravity_g: 0.126,
                mean_temp_c: -139.0,
                habitability: 0.03,
                semi_major_au: 0.01259,
                radius_km: 2_410.3,
                mass_earth: 0.0180,
                surface_pressure_bar: 0.0,
                has_surface: true,
                color: [112, 104, 96],
                axial_tilt_deg: 0.0,
                eccentricity: 0.0074,
                has_rings: false,
                atmosphere: "None (Vacuum)",
                mean_anomaly: 0.0,
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Titan",
                kind: BodyKind::Moon,
                parent_id: Some(7),
                orbit_radius: 0.40,
                orbital_period_days: 15.945,
                angle: 1.3,
                visual_radius: 0.019,
                gravity_g: 0.138,
                mean_temp_c: -179.0,
                habitability: 0.08,
                semi_major_au: 0.00817,
                radius_km: 2_574.7,
                mass_earth: 0.0225,
                surface_pressure_bar: 1.45,
                has_surface: true,
                color: [214, 168, 92],
                axial_tilt_deg: 0.3,
                eccentricity: 0.0288,
                has_rings: false,
                atmosphere: "Dense N2 / CH4 (1.45 bar)",
                mean_anomaly: 0.0,
                pos: DVec2::ZERO,
            },
            CelestialBody {
                name: "Rhea",
                kind: BodyKind::Moon,
                parent_id: Some(7),
                orbit_radius: 0.30,
                orbital_period_days: 4.518,
                angle: 4.6,
                visual_radius: 0.009,
                gravity_g: 0.026,
                mean_temp_c: -174.0,
                habitability: 0.02,
                semi_major_au: 0.00352,
                radius_km: 763.8,
                mass_earth: 0.0004,
                surface_pressure_bar: 0.0,
                has_surface: true,
                color: [196, 200, 206],
                axial_tilt_deg: 0.0,
                eccentricity: 0.0010,
                has_rings: false,
                atmosphere: "None (Vacuum)",
                mean_anomaly: 0.0,
                pos: DVec2::ZERO,
            },
            // A single representative "body" for the main belt. It has no
            // solid ground; expeditions anchor mining outposts to large members.
            CelestialBody {
                name: "Asteroid Belt",
                kind: BodyKind::AsteroidBelt,
                parent_id: Some(0),
                orbit_radius: orbit_radius_for(2.70),
                orbital_period_days: 365.25 * 2.70_f64.powf(1.5),
                angle: 2.8,
                visual_radius: 0.018,
                gravity_g: 0.0,
                mean_temp_c: -100.0,
                habitability: 0.0,
                semi_major_au: 2.70,
                radius_km: 470.0,
                mass_earth: 0.00016,
                surface_pressure_bar: 0.0,
                has_surface: false,
                color: [120, 116, 108],
                axial_tilt_deg: 0.0,
                eccentricity: 0.0,
                has_rings: false,
                atmosphere: "Vacuum (Belt)",
                mean_anomaly: 0.0,
                pos: DVec2::ZERO,
            },
        ];

        // Seed the uniform mean anomaly from the authored true anomaly once.
        let mut bodies = bodies;
        for body in &mut bodies {
            body.mean_anomaly = mean_anomaly_from_true(body.angle, body.eccentricity);
        }

        let mut rng = StdRng::seed_from_u64(seed ^ 0xA57E_201D);
        let mut asteroids = Vec::with_capacity(260);
        for _ in 0..260 {
            // Main belt sits between Mars (~1.7) and Jupiter (~2.9) display units.
            let r = rng.gen_range(2.06..2.44);
            let angle = rng.gen_range(0.0..TAU);
            // Kepler-like angular speed scaled relative to Earth's display orbit.
            let period = 365.25 * (r / orbit_radius_for(1.0)).powf(1.5);
            asteroids.push(Asteroid {
                orbit_radius: r,
                angle,
                angular_speed: TAU / period,
                size: rng.gen_range(0.8..2.2),
            });
        }

        let mut satellites = Vec::new();
        let mut add_sat = |name, parent_id, orbit_radius, period, radius, color| {
            satellites.push(Satellite {
                name,
                parent_id,
                orbit_radius,
                orbital_period_days: period,
                angle: rng.gen_range(0.0..TAU),
                visual_radius: radius,
                color,
                pos: DVec2::ZERO,
            });
        };
        // Minor satellites stay visual-only; the major moons above are full
        // bodies with landable surfaces.
        add_sat("Amalthea", 6, 0.055, 0.498, 0.007, [156, 132, 112]);
        add_sat("Himalia", 6, 0.160, 250.6, 0.005, [138, 130, 120]);
        add_sat("Mimas", 7, 0.100, 0.942, 0.005, [206, 208, 212]);
        add_sat("Enceladus", 7, 0.130, 1.370, 0.006, [226, 234, 240]);
        add_sat("Tethys", 7, 0.175, 1.888, 0.006, [198, 202, 208]);
        add_sat("Dione", 7, 0.230, 2.737, 0.006, [188, 190, 198]);

        let mut sys = Self {
            bodies,
            asteroids,
            satellites,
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
                body.mean_anomaly = (body.mean_anomaly
                    + (TAU / body.orbital_period_days) * dt_days)
                    .rem_euclid(TAU);
                body.angle = true_anomaly_from_mean(body.mean_anomaly, body.eccentricity);
            }
        }
        for sat in &mut self.satellites {
            if sat.orbital_period_days > 0.0 {
                sat.angle = (sat.angle + (TAU / sat.orbital_period_days) * dt_days)
                    .rem_euclid(TAU);
            }
        }
        for ast in &mut self.asteroids {
            ast.angle = (ast.angle + ast.angular_speed * dt_days).rem_euclid(TAU);
        }
        self.earth_day_angle = (self.earth_day_angle + TAU * dt_days).rem_euclid(TAU);
        self.update_positions();
    }

    /// Directly set a body's orbital phase (useful for deterministic scenarios
    /// and tests that need a particular departure geometry).
    pub fn set_true_anomaly(&mut self, body_idx: usize, true_anomaly: f64) {
        if let Some(body) = self.bodies.get_mut(body_idx) {
            body.mean_anomaly = mean_anomaly_from_true(true_anomaly, body.eccentricity);
            body.angle = true_anomaly_from_mean(body.mean_anomaly, body.eccentricity);
        }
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
            let r = b.visual_radius_at(b.angle);
            positions[i] = base + DVec2::new(b.angle.cos(), b.angle.sin()) * r;
        }
        for (i, pos) in positions.into_iter().enumerate() {
            self.bodies[i].pos = pos;
        }
        for sat in &mut self.satellites {
            let base = self
                .bodies
                .get(sat.parent_id)
                .map(|b| b.pos)
                .unwrap_or(DVec2::ZERO);
            sat.pos = base + DVec2::new(sat.angle.cos(), sat.angle.sin()) * sat.orbit_radius;
        }
        let earth_angle = self.bodies[self.earth_index].angle;
        self.earth_season_factor = earth_angle.sin() as f32;
    }

    pub fn earth_pos(&self) -> DVec2 {
        self.bodies[self.earth_index].pos
    }

    /// Earth's orbital (year) angle in radians, `0..TAU`. One full turn is one
    /// orbit (~365 days). This is the seasonal phase; the separate
    /// [`Self::earth_day_angle`] field is the daily rotation and must never
    /// drive seasons or outfits.
    pub fn earth_year_angle(&self) -> f64 {
        self.bodies[self.earth_index].angle
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn planet_indices(sys: &SolarSystem) -> Vec<usize> {
        sys.bodies
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                b.parent_id == Some(0)
                    && b.kind != BodyKind::Star
                    && b.kind != BodyKind::AsteroidBelt
            })
            .map(|(i, _)| i)
            .collect()
    }

    #[test]
    fn orbital_ordering_and_periods_are_physical() {
        let sys = SolarSystem::new(7);
        let planets: Vec<&CelestialBody> = planet_indices(&sys)
            .into_iter()
            .map(|i| &sys.bodies[i])
            .collect();
        assert!(planets.len() >= 6);

        // Larger semi-major axis => larger display radius, and strictly longer
        // orbital period (Kepler), with no crossings.
        for pair in planets.windows(2) {
            let inner = pair[0];
            let outer = pair[1];
            assert!(inner.semi_major_au < outer.semi_major_au);
            assert!(
                inner.orbit_radius < outer.orbit_radius,
                "{} display radius must stay inside {}",
                inner.name,
                outer.name
            );
            assert!(
                inner.orbital_period_days < outer.orbital_period_days,
                "{} should orbit faster than {}",
                inner.name,
                outer.name
            );
        }

        // Real-world period ratios should be preserved to a few percent.
        let earth = &sys.bodies[sys.earth_index];
        for body in planets {
            let expected = 365.25 * body.semi_major_au.powf(1.5);
            assert!(
                (body.orbital_period_days / expected - 1.0).abs() < 0.06,
                "{} period {:.1} vs Kepler {:.1}",
                body.name,
                body.orbital_period_days,
                expected
            );
            assert!(body.orbit_radius > 0.0 && body.orbit_radius < earth.orbit_radius * 20.0);
        }

        // The Moon must orbit Earth and stay inside the inner-planet spacing.
        let moon = &sys.bodies[4];
        assert_eq!(moon.kind, BodyKind::Moon);
        assert_eq!(moon.parent_id, Some(sys.earth_index));
        assert!(moon.orbit_radius < earth.orbit_radius * 0.25);
    }

    #[test]
    fn body_visuals_are_distinct() {
        let sys = SolarSystem::new(11);
        // Each body gets a distinguishable colour and relative size.
        for i in 0..sys.bodies.len() {
            for j in i + 1..sys.bodies.len() {
                let a = &sys.bodies[i];
                let b = &sys.bodies[j];
                let dr = (a.color[0] as i32 - b.color[0] as i32).abs()
                    + (a.color[1] as i32 - b.color[1] as i32).abs()
                    + (a.color[2] as i32 - b.color[2] as i32).abs();
                let size_close = (a.visual_radius - b.visual_radius).abs()
                    < (a.visual_radius.max(b.visual_radius) * 0.02);
                assert!(
                    dr > 24 || !size_close,
                    "{} and {} are visually ambiguous",
                    a.name,
                    b.name
                );
            }
        }

        // Gas giants are larger than terrestrial worlds, planets are smaller
        // than the Sun, and the Moon is smaller than Earth.
        let sun = &sys.bodies[0];
        let jupiter = sys.bodies.iter().find(|b| b.name == "Jupiter").unwrap();
        let mercury = sys.bodies.iter().find(|b| b.name == "Mercury").unwrap();
        assert!(jupiter.visual_radius > mercury.visual_radius * 3.0);
        assert!(jupiter.visual_radius < sun.visual_radius);
        assert!(sys.bodies[4].visual_radius < sys.bodies[sys.earth_index].visual_radius);
    }

    #[test]
    fn elliptical_orbits_stay_bounded() {
        let mut sys = SolarSystem::new(3);
        for body_idx in 0..sys.bodies.len() {
            let body = &sys.bodies[body_idx];
            if body.orbit_radius <= 0.0 {
                continue;
            }
            let a = body.orbit_radius;
            let e = body.eccentricity;
            // Sample a full revolution of true anomaly.
            let mut min = f64::MAX;
            let mut max = 0.0f64;
            for k in 0..72 {
                let ang = k as f64 / 72.0 * TAU;
                let r = body.visual_radius_at(ang);
                assert!(r > 0.0 && r.is_finite());
                min = min.min(r);
                max = max.max(r);
            }
            assert!(min >= a * (1.0 - e) * 0.999 - 1e-6);
            assert!(max <= a * (1.0 + e) * 1.001 + 1e-6);
        }
        // Stepping a full Earth year returns Earth to the start.
        let start = sys.earth_pos();
        sys.step(365.25);
        assert!((sys.earth_pos() - start).length() < 1e-6);
    }

    #[test]
    fn kepler_motion_speeds_up_at_perihelion() {
        let mut sys = SolarSystem::new(3);
        let mercury_idx = sys.body_index("Mercury").expect("Mercury");
        let body = sys.bodies[mercury_idx].clone();
        let e = body.eccentricity;
        assert!(e > 0.1);

        // Kepler's second law: dnu/dt is proportional to (1 + e cos nu)^2.
        let peri = body.angular_speed_at_true_anomaly(0.0);
        let aph = body.angular_speed_at_true_anomaly(PI_F64);
        let expected = ((1.0 + e) / (1.0 - e)).powi(2);
        assert!(
            (peri / aph - expected).abs() < 1e-6,
            "speed ratio {:.6} vs {:.6}",
            peri / aph,
            expected
        );
        assert!(peri / aph > 2.0, "Mercury must move >2x faster at perihelion");

        // Integrated motion near perihelion sweeps more angle than near aphelion.
        sys.set_true_anomaly(mercury_idx, -0.05);
        let before = sys.bodies[mercury_idx].angle;
        sys.step(0.1);
        let peri_sweep = (sys.bodies[mercury_idx].angle - before).rem_euclid(TAU);

        sys.set_true_anomaly(mercury_idx, PI_F64 - 0.05);
        let before = sys.bodies[mercury_idx].angle;
        sys.step(0.1);
        let aph_sweep = (sys.bodies[mercury_idx].angle - before).rem_euclid(TAU);

        assert!(
            peri_sweep > aph_sweep * 1.5,
            "perihelion sweep {:.6} vs aphelion {:.6}",
            peri_sweep,
            aph_sweep
        );

        // A full mean period returns the body to its starting true anomaly.
        sys.set_true_anomaly(mercury_idx, 0.8);
        let start = sys.bodies[mercury_idx].angle;
        let period = sys.bodies[mercury_idx].orbital_period_days;
        for _ in 0..40 {
            sys.step(period / 40.0);
        }
        let end = sys.bodies[mercury_idx].angle;
        let diff = (end - start).rem_euclid(TAU);
        assert!(
            diff.min(TAU - diff) < 1e-6,
            "full orbit should close: start {start:.6} end {end:.6}"
        );
    }

    #[test]
    fn moons_are_landable_and_gas_giants_are_aerostat_only() {
        let sys = SolarSystem::new(11);
        for name in ["Io", "Europa", "Ganymede", "Callisto", "Titan", "Rhea"] {
            let body = &sys.bodies[sys.body_index(name).unwrap_or_else(|| panic!("{name}"))];
            assert_eq!(body.kind, BodyKind::Moon);
            assert!(body.is_landable(), "{name} should have solid ground");
            assert!(body.can_host_colony());
            assert!(body.has_surface);
            assert!(body.orbital_period_days > 0.0);
        }
        for name in ["Jupiter", "Saturn"] {
            let body = &sys.bodies[sys.body_index(name).unwrap()];
            assert!(body.supports_aerostat());
            assert!(!body.is_landable(), "{name} has no solid surface");
            assert!(body.can_host_colony(), "{name} can host an aerostat");
        }
        let belt = &sys.bodies[sys.body_index("Asteroid Belt").expect("belt")];
        assert_eq!(belt.kind, BodyKind::AsteroidBelt);
        assert!(!belt.is_landable());
        assert!(belt.supports_mining_outpost());
        assert!(belt.can_host_colony());
    }

    #[test]
    fn satellites_orbit_their_gas_giants() {
        let mut sys = SolarSystem::new(5);
        assert!(sys.satellites.len() >= 4);
        for sat in &sys.satellites {
            assert!(sys.bodies[sat.parent_id].kind == BodyKind::GasGiant);
            assert!(sat.orbit_radius > sys.bodies[sat.parent_id].visual_radius * 0.15);
        }
        let before: Vec<_> = sys.satellites.iter().map(|s| s.pos).collect();
        sys.step(10.0);
        let moved = sys
            .satellites
            .iter()
            .zip(before.iter())
            .filter(|(s, p)| (s.pos - **p).length() > 1e-4)
            .count();
        assert_eq!(moved, sys.satellites.len());
        for sat in &sys.satellites {
            assert!((sat.pos - sys.bodies[sat.parent_id].pos).length() > 1e-6);
        }
    }
}
