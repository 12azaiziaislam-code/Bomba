//! Persistent start-menu preferences.
//!
//! The file is intentionally a tiny, hand-editable INI stored with the same
//! user-data root as the learning checkpoint:
//! `%APPDATA%/Genesis2D/settings.ini` on Windows.

use std::path::PathBuf;

const FILE_NAME: &str = "settings.ini";

pub const MIN_CITIZENS: usize = 100;
pub const MAX_CITIZENS: usize = 5000;
pub const MIN_SPEED: f64 = 0.2;
pub const MAX_SPEED: f64 = 5000.0;

#[derive(Clone, Debug, PartialEq)]
pub struct MenuSettings {
    pub day_night: bool,
    pub signals: bool,
    pub tribes: bool,
    pub max_citizens: usize,
    pub initial_speed: f64,
    pub seed: u64,
    /// Master sound-effect switch.
    pub audio_enabled: bool,
    /// Linear master volume in `0.0..=1.0`.
    pub audio_volume: f32,
    /// Low-volume synthesized wind and birds.
    pub ambient_audio: bool,
}

impl Default for MenuSettings {
    fn default() -> Self {
        Self {
            day_night: true,
            signals: true,
            tribes: true,
            max_citizens: 2200,
            initial_speed: 0.2,
            seed: 42,
            audio_enabled: true,
            audio_volume: 0.6,
            ambient_audio: true,
        }
    }
}

impl MenuSettings {
    pub fn load() -> Self {
        let mut out = Self::default();
        let Ok(text) = std::fs::read_to_string(Self::path()) else {
            return out;
        };
        for line in text.lines() {
            out.apply_line(line);
        }
        out.normalize();
        out
    }

    pub fn save(&self) -> std::io::Result<()> {
        let path = Self::path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut s = self.clone();
        s.normalize();
        let text = format!(
            "; Genesis 2D start-menu settings\n\
             ; Generated automatically. Safe to edit.\n\
             [menu]\n\
             day_night = {}\n\
             signals = {}\n\
             tribes = {}\n\
             max_citizens = {}\n\
             initial_speed = {:.3}\n\
             seed = {}\n\
             audio_enabled = {}\n\
             audio_volume = {:.3}\n\
             ambient_audio = {}\n",
            s.day_night,
            s.signals,
            s.tribes,
            s.max_citizens,
            s.initial_speed,
            s.seed,
            s.audio_enabled,
            s.audio_volume,
            s.ambient_audio
        );
        std::fs::write(path, text)
    }

    pub fn normalize(&mut self) {
        self.max_citizens = self.max_citizens.clamp(MIN_CITIZENS, MAX_CITIZENS);
        if !self.initial_speed.is_finite() {
            self.initial_speed = 0.2;
        }
        self.initial_speed = self.initial_speed.clamp(MIN_SPEED, MAX_SPEED);
        if !self.audio_volume.is_finite() {
            self.audio_volume = 0.6;
        }
        self.audio_volume = self.audio_volume.clamp(0.0, 1.0);
    }

    pub fn path() -> PathBuf {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            return PathBuf::from(appdata).join("Genesis2D").join(FILE_NAME);
        }
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("genesis2d")
                .join(FILE_NAME);
        }
        PathBuf::from("genesis2d_settings.ini")
    }

    fn apply_line(&mut self, line: &str) {
        let line = line.trim();
        if line.is_empty()
            || line.starts_with(';')
            || line.starts_with('#')
            || line.starts_with('[')
        {
            return;
        }
        let Some((key, raw)) = line.split_once('=') else {
            return;
        };
        let key = key.trim().to_ascii_lowercase();
        let raw = raw.trim();
        match key.as_str() {
            "day_night" | "daynight" => {
                if let Some(v) = parse_bool(raw) {
                    self.day_night = v;
                }
            }
            "signals" | "signals_and_vision" => {
                if let Some(v) = parse_bool(raw) {
                    self.signals = v;
                }
            }
            "tribes" => {
                if let Some(v) = parse_bool(raw) {
                    self.tribes = v;
                }
            }
            "max_citizens" | "max_beings" => {
                if let Ok(v) = raw.parse::<usize>() {
                    self.max_citizens = v;
                }
            }
            "initial_speed" | "time_scale" => {
                if let Ok(v) = raw.parse::<f64>() {
                    self.initial_speed = v;
                }
            }
            "seed" => {
                if let Ok(v) = raw.parse::<u64>() {
                    self.seed = v;
                }
            }
            "audio_enabled" | "sound" | "sfx" => {
                if let Some(v) = parse_bool(raw) {
                    self.audio_enabled = v;
                }
            }
            "audio_volume" | "volume" => {
                if let Ok(v) = raw.parse::<f32>() {
                    self.audio_volume = v;
                }
            }
            "ambient_audio" | "ambient" => {
                if let Some(v) = parse_bool(raw) {
                    self.ambient_audio = v;
                }
            }
            _ => {}
        }
    }
}

fn parse_bool(raw: &str) -> Option<bool> {
    match raw.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_clamps_menu_settings() {
        let mut s = MenuSettings::default();
        for line in [
            "day_night = false",
            "signals = 0",
            "tribes = yes",
            "max_citizens = 999999",
            "initial_speed = -5",
            "seed = 123456789",
            "audio_enabled = off",
            "audio_volume = 7.5",
            "ambient_audio = no",
            "[menu]",
        ] {
            s.apply_line(line);
        }
        s.normalize();
        assert!(!s.day_night);
        assert!(!s.signals);
        assert!(s.tribes);
        assert_eq!(s.max_citizens, MAX_CITIZENS);
        assert_eq!(s.initial_speed, MIN_SPEED);
        assert_eq!(s.seed, 123_456_789);
        assert!(!s.audio_enabled);
        assert_eq!(s.audio_volume, 1.0);
        assert!(!s.ambient_audio);
    }
}
