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
}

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

    pub fn is_landable(&self) -> bool {
        matches!(
            self.kind,
            BodyKind::Terrestrial | BodyKind::Moon | BodyKind::GasGiant
        )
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
                pos: DVec2::ZERO,
            },
        ];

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
        // Galilean moons of Jupiter (index 6).
        add_sat("Io", 6, 0.052, 1.77, 0.013, [230, 212, 120]);
        add_sat("Europa", 6, 0.078, 3.55, 0.011, [224, 230, 240]);
        add_sat("Ganymede", 6, 0.110, 7.15, 0.015, [172, 160, 142]);
        add_sat("Callisto", 6, 0.150, 16.69, 0.014, [124, 114, 104]);
        // Principal moons of Saturn (index 7).
        add_sat("Titan", 7, 0.205, 15.95, 0.016, [212, 176, 104]);
        add_sat("Rhea", 7, 0.135, 4.52, 0.009, [200, 204, 210]);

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
                body.angle =
                    (body.angle + (TAU / body.orbital_period_days) * dt_days).rem_euclid(TAU);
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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn planet_indices(sys: &SolarSystem) -> Vec<usize> {
        sys.bodies
            .iter()
            .enumerate()
            .filter(|(_, b)| b.parent_id == Some(0) && b.kind != BodyKind::Star)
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
