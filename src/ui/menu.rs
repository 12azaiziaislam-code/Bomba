//! Persistent start-menu preferences.
//!
//! The file is intentionally a tiny, hand-editable INI stored with the same
//! user-data root as the learning checkpoint:
//! `%APPDATA%/Genesis2D/settings.ini` on Windows.

use crate::sim::mod_pack::ModSelection;
use std::path::PathBuf;

const FILE_NAME: &str = "settings.ini";

pub const MIN_CITIZENS: usize = 100;
pub const MAX_CITIZENS: usize = 5000;
pub const MIN_SPEED: f64 = 0.2;
pub const MAX_SPEED: f64 = 5000.0;

/// Accessible, user-facing display scale. The renderer multiplies the native
/// pixels-per-point (egui's zoom factor) by this factor, so 1.0 keeps the
/// current look. 1.5 is the documented 150% preset.
pub const MIN_UI_SCALE: f32 = 0.8;
pub const MAX_UI_SCALE: f32 = 1.5;
/// Body text size in points. This is the size of the default `Body` text
/// style; other named styles scale proportionally.
pub const MIN_FONT_SIZE: f32 = 10.0;
pub const MAX_FONT_SIZE: f32 = 18.0;
pub const DEFAULT_FONT_SIZE: f32 = 12.8;

/// Colour-vision friendly accent palettes. The default palette is the
/// blue/gold theme; the other two avoid red-green pairings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorBlindPalette {
    #[default]
    Default,
    Deuteranopia,
    Protanopia,
}

impl ColorBlindPalette {
    pub const ALL: [Self; 3] = [Self::Default, Self::Deuteranopia, Self::Protanopia];

    pub fn id(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Deuteranopia => "deuteranopia",
            Self::Protanopia => "protanopia",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Deuteranopia => "Deuteranopia",
            Self::Protanopia => "Protanopia",
        }
    }

    /// Parse the persisted id, accepting a few obvious aliases and the legacy
    /// numeric ids so hand-edited files keep working.
    pub fn from_id(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "default" | "none" | "0" => Some(Self::Default),
            "deuteranopia" | "deuteranomaly" | "1" => Some(Self::Deuteranopia),
            "protanopia" | "protanomaly" | "2" => Some(Self::Protanopia),
            _ => None,
        }
    }
}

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
    /// Accessible UI scale in `MIN_UI_SCALE..=MAX_UI_SCALE`.
    pub ui_scale: f32,
    /// Body font size in points.
    pub font_size: f32,
    /// Brighter text, strokes and selection colours when true.
    pub high_contrast: bool,
    /// Colour-vision friendly accent palette.
    pub color_blind: ColorBlindPalette,
    /// Disable UI transitions and pulsing decorations.
    pub reduce_motion: bool,
    /// Show the live FPS badge in the top bar.
    pub show_fps: bool,
    /// True once the guided tutorial reached its final objective. Intermediate
    /// progress is derived from the live world and is never stored here.
    pub tutorial_done: bool,
    /// Global switch for content packs under `mods/`. Applied at startup.
    pub mods_enabled: bool,
    /// Pack ids that must not load. Ids are stable strings from `mod.json`.
    pub disabled_mods: Vec<String>,
    /// Preferred pack ids, first to last. Dependencies still load first.
    pub mod_load_order: Vec<String>,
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
            ui_scale: 1.0,
            font_size: DEFAULT_FONT_SIZE,
            high_contrast: false,
            color_blind: ColorBlindPalette::Default,
            reduce_motion: false,
            show_fps: true,
            tutorial_done: false,
            mods_enabled: true,
            disabled_mods: Vec::new(),
            mod_load_order: Vec::new(),
        }
    }
}

impl MenuSettings {
    pub fn load() -> Self {
        match std::fs::read_to_string(Self::path()) {
            Ok(text) => Self::from_ini(&text),
            Err(_) => Self::default(),
        }
    }

    /// Parse an INI document. Kept public and filesystem-free so the exact
    /// serialisation round-trip can be unit tested.
    pub fn from_ini(text: &str) -> Self {
        let mut out = Self::default();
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
        std::fs::write(path, self.to_ini_string())
    }

    /// Canonical INI representation written by [`Self::save`].
    pub fn to_ini_string(&self) -> String {
        let mut s = self.clone();
        s.normalize();
        format!(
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
             ambient_audio = {}\n\
             [ui]\n\
             ui_scale = {:.2}\n\
             font_size = {:.1}\n\
             high_contrast = {}\n\
             color_blind = {}\n\
             reduce_motion = {}\n\
             show_fps = {}\n\
[tutorial]\n\
             tutorial_done = {}\n\
             [mods]\n\
             content_packs_enabled = {}\n\
             disabled_mods = {}\n\
             mod_load_order = {}\n",
            s.day_night,
            s.signals,
            s.tribes,
            s.max_citizens,
            s.initial_speed,
            s.seed,
            s.audio_enabled,
            s.audio_volume,
            s.ambient_audio,
            s.ui_scale,
            s.font_size,
            s.high_contrast,
            s.color_blind.id(),
            s.reduce_motion,
            s.show_fps,
            s.tutorial_done,
            s.mods_enabled,
            s.disabled_mods.join(","),
            s.mod_load_order.join(",")
        )
    }

    /// The effective pack selection used by the loader. Content is immutable
    /// after startup, so a change here applies on the next launch.
    pub fn mod_selection(&self) -> ModSelection {
        let mut selection = ModSelection::default();
        selection.enabled = self.mods_enabled;
        selection.disabled = self.disabled_mods.iter().cloned().collect();
        selection.order = self.mod_load_order.clone();
        selection.normalized()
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
        if !self.ui_scale.is_finite() {
            self.ui_scale = 1.0;
        }
        self.ui_scale = self.ui_scale.clamp(MIN_UI_SCALE, MAX_UI_SCALE);
        if !self.font_size.is_finite() {
            self.font_size = DEFAULT_FONT_SIZE;
        }
        self.font_size = self.font_size.clamp(MIN_FONT_SIZE, MAX_FONT_SIZE);
        self.disabled_mods = normalize_id_list(std::mem::take(&mut self.disabled_mods));
        self.mod_load_order = normalize_id_list(std::mem::take(&mut self.mod_load_order));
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
            "ui_scale" | "scale" => {
                if let Ok(v) = raw.parse::<f32>() {
                    self.ui_scale = v;
                }
            }
            "font_size" | "text_size" => {
                if let Ok(v) = raw.parse::<f32>() {
                    self.font_size = v;
                }
            }
            "high_contrast" | "contrast" => {
                if let Some(v) = parse_bool(raw) {
                    self.high_contrast = v;
                } else if raw.eq_ignore_ascii_case("high") {
                    self.high_contrast = true;
                } else if raw.eq_ignore_ascii_case("normal") {
                    self.high_contrast = false;
                }
            }
            "color_blind" | "colour_blind" | "palette" => {
                if let Some(v) = ColorBlindPalette::from_id(raw) {
                    self.color_blind = v;
                }
            }
            "reduce_motion" | "motion" => {
                if let Some(v) = parse_bool(raw) {
                    self.reduce_motion = v;
                }
            }
            "show_fps" | "fps" => {
                if let Some(v) = parse_bool(raw) {
                    self.show_fps = v;
                }
            }
            "tutorial_done" | "tutorial_complete" | "tutorial" => {
                if let Some(v) = parse_bool(raw) {
                    self.tutorial_done = v;
                }
            }
            "content_packs_enabled" | "mods_enabled" | "content_packs" => {
                if let Some(v) = parse_bool(raw) {
                    self.mods_enabled = v;
                }
            }
            "disabled_mods" | "disabled_packs" => {
                self.disabled_mods = parse_id_list(raw);
            }
            "mod_load_order" | "load_order" => {
                self.mod_load_order = parse_id_list(raw);
            }
            _ => {}
        }
    }
}

fn parse_id_list(raw: &str) -> Vec<String> {
    normalize_id_list(raw.split(',').map(str::to_string).collect())
}

fn normalize_id_list(ids: Vec<String>) -> Vec<String> {
    let mut seen = std::collections::BTreeSet::new();
    ids.into_iter()
        .map(|id| id.trim().to_ascii_lowercase())
        .filter(|id| !id.is_empty() && seen.insert(id.clone()))
        .collect()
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

    #[test]
    fn accessibility_settings_clamp_to_safe_ranges() {
        let mut s = MenuSettings::default();
        for line in [
            "ui_scale = 9.0",
            "font_size = -4",
            "high_contrast = high",
            "color_blind = deuteranopia",
            "reduce_motion = yes",
            "show_fps = off",
        ] {
            s.apply_line(line);
        }
        s.normalize();
        assert_eq!(s.ui_scale, MAX_UI_SCALE);
        assert_eq!(s.font_size, MIN_FONT_SIZE);
        assert!(s.high_contrast);
        assert_eq!(s.color_blind, ColorBlindPalette::Deuteranopia);
        assert!(s.reduce_motion);
        assert!(!s.show_fps);

        s.ui_scale = f32::NAN;
        s.font_size = f32::INFINITY;
        s.normalize();
        assert_eq!(s.ui_scale, 1.0);
        assert_eq!(s.font_size, DEFAULT_FONT_SIZE);
    }

    #[test]
    fn ini_round_trip_preserves_accessibility_settings() {
        let mut s = MenuSettings::default();
        s.ui_scale = 1.25;
        s.font_size = 15.0;
        s.high_contrast = true;
        s.color_blind = ColorBlindPalette::Protanopia;
        s.reduce_motion = true;
        s.show_fps = false;
        s.tutorial_done = true;
        let text = s.to_ini_string();
        assert!(text.contains("color_blind = protanopia"));
        assert!(text.contains("tutorial_done = true"));
        let back = MenuSettings::from_ini(&text);
        assert_eq!(back, s);
    }

    #[test]
    fn tutorial_completion_flag_is_optional_and_hand_editable() {
        let plain = MenuSettings::from_ini("[menu]\nseed = 7\n");
        assert!(!plain.tutorial_done, "missing key must default to false");

        let done = MenuSettings::from_ini("[tutorial]\ntutorial_done = yes\n");
        assert!(done.tutorial_done);

        let reset = MenuSettings::from_ini(&done.to_ini_string());
        assert!(reset.tutorial_done);

        let cleared = MenuSettings::from_ini("tutorial_done = 0\n");
        assert!(!cleared.tutorial_done);
    }

    #[test]
    fn mod_selection_persists_and_round_trips() {
        let mut s = MenuSettings::default();
        assert!(s.mod_selection().enabled);
        s.mods_enabled = false;
        s.disabled_mods = vec![" Example ".into(), "example".into(), "glassworks".into()];
        s.mod_load_order = vec!["Glassworks".into(), "example".into()];
        s.normalize();
        assert_eq!(s.disabled_mods, vec!["example", "glassworks"]);
        assert_eq!(s.mod_load_order, vec!["glassworks", "example"]);
        let text = s.to_ini_string();
        assert!(text.contains("content_packs_enabled = false"), "{text}");
        assert!(text.contains("disabled_mods = example,glassworks"), "{text}");
        let back = MenuSettings::from_ini(&text);
        assert_eq!(back, s);
        let selection = back.mod_selection();
        assert!(!selection.enabled);
        assert!(!selection.is_enabled("other"));
        let mut enabled = selection.clone();
        enabled.enabled = true;
        assert!(!enabled.is_enabled("example"));
        assert!(enabled.is_enabled("other"));
        assert_eq!(selection.order, vec!["glassworks", "example"]);
    }

    #[test]
    fn palette_ids_are_stable_and_parse_back() {
        for palette in ColorBlindPalette::ALL {
            assert_eq!(
                ColorBlindPalette::from_id(palette.id()),
                Some(palette),
                "id {} must round-trip",
                palette.id()
            );
            assert!(!palette.label().is_empty());
        }
        assert_eq!(ColorBlindPalette::from_id("bogus"), None);
    }
}
