//! Minimal, dependency-light procedural audio layer.
//!
//! Everything heard in the game is synthesized at runtime from sine, saw and
//! filtered-noise oscillators; no sound files are shipped or loaded. The design
//! deliberately separates the testable logic ([`SoundBus`], [`AudioWatcher`],
//! [`Mixer`]) from the device layer ([`AudioEngine`]) so the sound bus can be
//! exercised without an audio device.
//!
//! Threading model:
//! - the UI/simulation thread only pushes bounded, rate-limited commands into a
//!   `sync_channel` with `try_send`; it never waits for the audio callback,
//! - the device callback drains that channel, mixes a fixed number of voices
//!   and writes samples; it performs no allocation and no locking,
//! - settings (enabled/volume/ambient) live in atomics so a slider movement is
//!   heard on the very next buffer even if the command queue is full.
//!
//! If no output device exists (CI, remote desktop, headless servers, a busy
//! WASAPI endpoint, ...) initialization fails softly: the engine stays silent,
//! reports `available() == false`, and the game continues normally.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

const TAU: f32 = std::f32::consts::TAU;

/// Hard cap on simultaneously mixed sound-effect voices.
pub const MAX_VOICES: usize = 12;
/// Hard cap on sounds waiting in the UI-side queue.
pub const MAX_PENDING_SOUNDS: usize = 24;
/// Bounded hand-off queue between the UI thread and the audio callback.
const COMMAND_CAPACITY: usize = 32;

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioSettings {
    pub enabled: bool,
    /// Linear master volume in `0.0..=1.0`.
    pub volume: f32,
    /// Low, continuous wind and bird ambience.
    pub ambient: bool,
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            volume: 0.6,
            ambient: true,
        }
    }
}

impl AudioSettings {
    pub fn normalized(mut self) -> Self {
        if !self.volume.is_finite() {
            self.volume = 0.6;
        }
        self.volume = self.volume.clamp(0.0, 1.0);
        self
    }
}

// ---------------------------------------------------------------------------
// Sound catalogue
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum SoundId {
    UiClick = 0,
    BuildComplete = 1,
    Discovery = 2,
    Birth = 3,
    Death = 4,
    WarRaid = 5,
    Launch = 6,
}

pub const SOUND_COUNT: usize = 7;

impl SoundId {
    #[cfg(test)]
    pub const ALL: [SoundId; SOUND_COUNT] = [
        SoundId::UiClick,
        SoundId::BuildComplete,
        SoundId::Discovery,
        SoundId::Birth,
        SoundId::Death,
        SoundId::WarRaid,
        SoundId::Launch,
    ];

    fn index(self) -> usize {
        self as usize
    }

    /// Minimum spacing between two triggers of the same sound. Batch simulation
    /// events (births, deaths, raids) can fire every tick at 25000x speed; this
    /// keeps the mix readable instead of a machine-gun rattle.
    fn cooldown_ms(self) -> u64 {
        match self {
            SoundId::UiClick => 45,
            SoundId::BuildComplete => 260,
            SoundId::Discovery => 700,
            SoundId::Birth => 1_200,
            SoundId::Death => 900,
            SoundId::WarRaid => 1_400,
            SoundId::Launch => 450,
        }
    }

    /// Higher priority voices win the last free slot; lower-priority ambience
    /// like a click never evicts a rocket launch.
    fn priority(self) -> u8 {
        match self {
            SoundId::UiClick => 1,
            SoundId::Birth | SoundId::Death => 2,
            SoundId::BuildComplete | SoundId::Discovery => 3,
            SoundId::WarRaid => 4,
            SoundId::Launch => 5,
        }
    }

    fn base_gain(self) -> f32 {
        match self {
            SoundId::UiClick => 0.22,
            SoundId::BuildComplete => 0.30,
            SoundId::Discovery => 0.28,
            SoundId::Birth => 0.13,
            SoundId::Death => 0.17,
            SoundId::WarRaid => 0.38,
            SoundId::Launch => 0.34,
        }
    }

    fn duration(self) -> f32 {
        match self {
            SoundId::UiClick => 0.055,
            SoundId::BuildComplete => 0.52,
            SoundId::Discovery => 0.80,
            SoundId::Birth => 0.34,
            SoundId::Death => 0.70,
            SoundId::WarRaid => 0.60,
            SoundId::Launch => 1.45,
        }
    }
}

// ---------------------------------------------------------------------------
// Sound bus (pure, testable)
// ---------------------------------------------------------------------------

/// UI-side gate: mute/volume, per-sound cooldown and a bounded pending queue.
pub struct SoundBus {
    enabled: bool,
    volume: f32,
    pending: VecDeque<SoundId>,
    last_ms: [Option<u64>; SOUND_COUNT],
}

impl SoundBus {
    pub fn new(settings: AudioSettings) -> Self {
        let settings = settings.normalized();
        Self {
            enabled: settings.enabled,
            volume: settings.volume,
            pending: VecDeque::with_capacity(MAX_PENDING_SOUNDS),
            last_ms: [None; SOUND_COUNT],
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn set_volume(&mut self, volume: f32) {
        self.volume = if volume.is_finite() {
            volume.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    pub fn enabled(&self) -> bool {
        self.enabled && self.volume > 1e-4
    }

    /// Gate one sound request. Returns `true` only when it was actually queued.
    /// `now_ms` is injectable so tests need no sleeping.
    pub fn request(&mut self, id: SoundId, now_ms: u64) -> bool {
        if !self.enabled() {
            return false;
        }
        let idx = id.index();
        if let Some(last) = self.last_ms[idx] {
            if now_ms.saturating_sub(last) < id.cooldown_ms() {
                return false;
            }
        }
        if self.pending.len() >= MAX_PENDING_SOUNDS {
            return false;
        }
        self.pending.push_back(id);
        self.last_ms[idx] = Some(now_ms);
        true
    }

    #[cfg(test)]
    pub fn pop(&mut self) -> Option<SoundId> {
        self.pending.pop_front()
    }

    #[cfg(test)]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
}

// ---------------------------------------------------------------------------
// Simulation event watcher
// ---------------------------------------------------------------------------

/// Cheap counter snapshot taken once per frame from the simulation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimAudioCounters {
    pub births: u64,
    pub deaths: u64,
    pub wars: u64,
    pub raids: u64,
    pub discoveries: u64,
    pub launches: u64,
    pub completed_buildings: u64,
}

/// Turns monotonic simulation counters into discrete, de-duplicated events.
/// The first snapshot is always treated as a baseline, so loading a mature
/// world does not fire a burst of "birth" sounds for history it inherited.
pub struct AudioWatcher {
    last: SimAudioCounters,
    primed: bool,
}

impl AudioWatcher {
    pub fn new() -> Self {
        Self {
            last: SimAudioCounters::default(),
            primed: false,
        }
    }

    pub fn reset(&mut self, counters: SimAudioCounters) {
        self.last = counters;
        self.primed = true;
    }

    #[cfg(test)]
    pub fn last(&self) -> SimAudioCounters {
        self.last
    }

    /// Queue at most one sound per changed category. Returns the sounds that
    /// passed both the cooldown and the bounded queue.
    pub fn poll(
        &mut self,
        next: SimAudioCounters,
        now_ms: u64,
        bus: &mut SoundBus,
    ) -> Vec<SoundId> {
        if !self.primed {
            self.reset(next);
            return Vec::new();
        }
        let mut out = Vec::with_capacity(7);
        let mut emit = |changed: bool, id: SoundId, out: &mut Vec<SoundId>| {
            if changed && bus.request(id, now_ms) {
                out.push(id);
            }
        };
        emit(
            next.launches > self.last.launches,
            SoundId::Launch,
            &mut out,
        );
        emit(next.wars > self.last.wars, SoundId::WarRaid, &mut out);
        emit(next.raids > self.last.raids, SoundId::WarRaid, &mut out);
        emit(
            next.discoveries > self.last.discoveries,
            SoundId::Discovery,
            &mut out,
        );
        emit(
            next.completed_buildings > self.last.completed_buildings,
            SoundId::BuildComplete,
            &mut out,
        );
        emit(next.births > self.last.births, SoundId::Birth, &mut out);
        emit(next.deaths > self.last.deaths, SoundId::Death, &mut out);
        self.last = next;
        out
    }
}

impl Default for AudioWatcher {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Synthesis: voices
// ---------------------------------------------------------------------------

struct Voice {
    id: SoundId,
    t: f32,
    dur: f32,
    phase: f32,
    phase2: f32,
    rng: u32,
    noise_lp: f32,
    gain: f32,
}

impl Voice {
    fn new(id: SoundId) -> Self {
        let seed = 0x9E37_79B9u32
            .wrapping_mul(id.index() as u32 + 1)
            .wrapping_add(0x85EB_CA6B);
        Self {
            id,
            t: 0.0,
            dur: id.duration(),
            phase: 0.0,
            phase2: 0.0,
            rng: seed | 1,
            noise_lp: 0.0,
            gain: id.base_gain(),
        }
    }

    fn finished(&self) -> bool {
        self.t >= self.dur
    }

    fn progress(&self) -> f32 {
        (self.t / self.dur.max(1e-4)).clamp(0.0, 1.0)
    }

    fn noise(&mut self) -> f32 {
        // Xorshift32: cheap, deterministic, no allocation.
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        (x as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    fn osc(&mut self, freq: f32, sr: f32) -> f32 {
        self.phase = (self.phase + TAU * freq / sr) % TAU;
        self.phase.sin()
    }

    fn osc2(&mut self, freq: f32, sr: f32) -> f32 {
        self.phase2 = (self.phase2 + TAU * freq / sr) % TAU;
        self.phase2.sin()
    }

    fn saw(&mut self, freq: f32, sr: f32) -> f32 {
        self.phase = (self.phase + TAU * freq / sr) % TAU;
        (self.phase / std::f32::consts::PI) - 1.0
    }

    /// Generate one mono sample and advance the voice.
    fn next(&mut self, sr: f32) -> f32 {
        if self.finished() {
            return 0.0;
        }
        let p = self.progress();
        let t = self.t;
        let dt = 1.0 / sr.max(1.0);

        let sample = match self.id {
            SoundId::UiClick => {
                let f = 1_500.0 - 620.0 * p;
                let a = self.osc(f, sr);
                let b = self.osc2(f * 1.61, sr);
                let env = (t / 0.002).min(1.0) * (1.0 - p).powf(5.0);
                (a * 0.75 + b * 0.25) * env
            }
            SoundId::BuildComplete => {
                // Four-note rising arpeggio, each note with its own attack.
                let notes = [523.25_f32, 659.25, 783.99, 1_046.50];
                let scaled = p * notes.len() as f32;
                let idx = (scaled.floor() as usize).min(notes.len() - 1);
                let local = scaled - scaled.floor();
                let f = notes[idx];
                let a = self.osc(f, sr);
                let b = self.osc2(f * 2.0, sr);
                let note_env = (local * 24.0).min(1.0) * (1.0 - local).powf(0.75);
                let tail = (1.0 - p).powf(0.6);
                (a + b * 0.28) * note_env * tail * 0.8
            }
            SoundId::Discovery => {
                let f = 660.0 + 700.0 * p * p;
                let a = self.osc(f, sr);
                let b = self.osc2(f * 2.51, sr);
                let c = self.osc2(f * 3.99, sr);
                let env = (t / 0.06).min(1.0) * (1.0 - p).powf(1.8);
                (a * 0.7 + b * 0.22 + c * 0.08) * env
            }
            SoundId::Birth => {
                let f = 430.0 + 260.0 * p;
                let a = self.osc(f, sr);
                let b = self.osc2(f * 2.0, sr);
                let env = (t / 0.035).min(1.0) * (1.0 - p).powf(2.2);
                (a + b * 0.18) * env
            }
            SoundId::Death => {
                let f = 196.0 - 96.0 * p;
                let a = self.osc(f, sr);
                let b = self.osc2(f * 0.5, sr);
                let env = (t / 0.02).min(1.0) * (1.0 - p).powf(2.0);
                (a * 0.8 + b * 0.2) * env
            }
            SoundId::WarRaid => {
                let f = 92.0 - 38.0 * p;
                let a = self.saw(f, sr);
                let n = self.noise();
                self.noise_lp += (n - self.noise_lp) * 0.08;
                let env = (t / 0.006).min(1.0) * (1.0 - p).powf(1.4);
                (a * 0.45 + self.noise_lp * 0.55) * env
            }
            SoundId::Launch => {
                let f = 58.0 + 240.0 * p * p;
                let a = self.saw(f, sr);
                let b = self.osc2(f * 0.5, sr);
                let n = self.noise();
                self.noise_lp += (n - self.noise_lp) * 0.035;
                let env = (t / 0.16).min(1.0) * (1.0 - p).powf(0.55);
                (a * 0.30 + b * 0.22 + self.noise_lp * 0.48) * env
            }
        };

        self.t += dt;
        (sample * self.gain).clamp(-1.0, 1.0)
    }
}

// ---------------------------------------------------------------------------
// Synthesis: ambience
// ---------------------------------------------------------------------------

/// Continuous, very quiet wind with sparse synthesized bird chirps. The state
/// is tiny and the whole generator is allocation-free.
struct Ambient {
    t: f32,
    rng: u32,
    wind_lp: f32,
    next_bird: f32,
    bird_t: f32,
    bird_dur: f32,
    bird_base: f32,
    bird_notes: u8,
    bird_phase: f32,
}

impl Ambient {
    fn new() -> Self {
        Self {
            t: 0.0,
            rng: 0x1BAD_B002,
            wind_lp: 0.0,
            next_bird: 2.5,
            bird_t: 0.0,
            bird_dur: 0.0,
            bird_base: 2_000.0,
            bird_notes: 3,
            bird_phase: 0.0,
        }
    }

    fn rand01(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        x as f32 / u32::MAX as f32
    }

    fn next(&mut self, sr: f32) -> f32 {
        let dt = 1.0 / sr.max(1.0);
        self.t += dt;

        let white = self.rand01() * 2.0 - 1.0;
        // One-pole low-pass shapes white noise into soft wind.
        self.wind_lp += (white - self.wind_lp) * 0.0025;
        let gust = 0.55 + 0.45 * (self.t * 0.11).sin() * (self.t * 0.037 + 0.7).sin().abs();
        let wind = self.wind_lp * 0.10 * gust + (self.t * TAU * 0.09).sin() * 0.004;

        self.next_bird -= dt;
        if self.next_bird <= 0.0 && self.bird_dur <= 0.0 {
            self.bird_t = 0.0;
            self.bird_dur = 0.20 + self.rand01() * 0.18;
            self.bird_base = 1_800.0 + self.rand01() * 1_400.0;
            self.bird_notes = 2 + (self.rand01() * 3.0) as u8;
            self.next_bird = 3.0 + self.rand01() * 7.0;
        }

        let mut bird = 0.0;
        if self.bird_dur > 0.0 {
            self.bird_t += dt;
            let bp = (self.bird_t / self.bird_dur).clamp(0.0, 1.0);
            let scaled = bp * self.bird_notes.max(1) as f32;
            let note = scaled.floor() as i32;
            let local = scaled - scaled.floor();
            let f = self.bird_base * (1.0 + 0.11 * (note.rem_euclid(3) as f32));
            self.bird_phase = (self.bird_phase + TAU * f / sr.max(1.0)) % TAU;
            let note_env = (local * (1.0 - local) * 4.0).clamp(0.0, 1.0);
            bird = self.bird_phase.sin() * 0.016 * note_env * (1.0 - bp).sqrt();
            if bp >= 1.0 {
                self.bird_dur = 0.0;
            }
        }

        (wind + bird).clamp(-0.2, 0.2)
    }
}

// ---------------------------------------------------------------------------
// Mixer (pure, testable)
// ---------------------------------------------------------------------------

pub struct Mixer {
    voices: [Option<Voice>; MAX_VOICES],
    ambient: Ambient,
    ambient_enabled: bool,
    enabled: bool,
    volume: f32,
}

impl Mixer {
    pub fn new(settings: AudioSettings) -> Self {
        let settings = settings.normalized();
        Self {
            voices: std::array::from_fn(|_| None),
            ambient: Ambient::new(),
            ambient_enabled: settings.ambient,
            enabled: settings.enabled,
            volume: settings.volume,
        }
    }

    pub fn set_settings(&mut self, settings: AudioSettings) {
        let settings = settings.normalized();
        self.enabled = settings.enabled;
        self.volume = settings.volume;
        self.ambient_enabled = settings.ambient;
    }

    #[cfg(test)]
    pub fn active_voices(&self) -> usize {
        self.voices.iter().filter(|v| v.is_some()).count()
    }

    /// Trigger a voice, stealing the least valuable lower-priority slot when
    /// the pool is full. Equal-or-higher priority voices are never evicted, so
    /// a burst of clicks cannot drown out war or launch cues.
    pub fn trigger(&mut self, id: SoundId) -> bool {
        if let Some(slot) = self.voices.iter_mut().find(|v| v.is_none()) {
            *slot = Some(Voice::new(id));
            return true;
        }
        let new_priority = id.priority();
        let mut best: Option<(usize, u8, f32)> = None;
        for (i, slot) in self.voices.iter().enumerate() {
            if let Some(v) = slot {
                if v.id.priority() >= new_priority {
                    continue;
                }
                let score = v.id.priority() as f32 * 100.0 + (1.0 - v.progress()) * 10.0;
                if best.map(|(_, _, s)| score < s).unwrap_or(true) {
                    best = Some((i, v.id.priority(), score));
                }
            }
        }
        if let Some((idx, _, _)) = best {
            self.voices[idx] = Some(Voice::new(id));
            true
        } else {
            false
        }
    }

    /// Mix one mono sample. `sr` is the device sample rate in Hz.
    pub fn next_sample(&mut self, sr: f32) -> f32 {
        // Always advance voices, even while muted: a muted engine must not
        // accumulate stale voices that all fire when unmuted.
        let mut mix = 0.0;
        for slot in &mut self.voices {
            if let Some(voice) = slot {
                mix += voice.next(sr);
                if voice.finished() {
                    *slot = None;
                }
            }
        }
        if !self.enabled || self.volume <= 1e-4 {
            return 0.0;
        }
        if self.ambient_enabled {
            mix += self.ambient.next(sr);
        }
        (mix * self.volume).tanh()
    }
}

// ---------------------------------------------------------------------------
// Device layer
// ---------------------------------------------------------------------------

struct Shared {
    enabled: AtomicBool,
    /// `f32::to_bits` storage keeps settings lock-free for the callback.
    volume: AtomicU32,
    ambient: AtomicBool,
    failed: AtomicBool,
}

impl Shared {
    fn new(settings: AudioSettings) -> Self {
        Self {
            enabled: AtomicBool::new(settings.enabled),
            volume: AtomicU32::new(settings.volume.to_bits()),
            ambient: AtomicBool::new(settings.ambient),
            failed: AtomicBool::new(false),
        }
    }

    fn settings(&self) -> AudioSettings {
        AudioSettings {
            enabled: self.enabled.load(Ordering::Relaxed),
            volume: f32::from_bits(self.volume.load(Ordering::Relaxed)),
            ambient: self.ambient.load(Ordering::Relaxed),
        }
        .normalized()
    }
}

/// Owns the optional output stream. Construction never panics and never blocks
/// the simulation: on any device error the engine simply becomes a silent bus.
pub struct AudioEngine {
    bus: SoundBus,
    watcher: AudioWatcher,
    tx: Option<SyncSender<SoundId>>,
    shared: Arc<Shared>,
    _stream: Option<cpal::Stream>,
}

impl AudioEngine {
    pub fn new(settings: AudioSettings) -> Self {
        let settings = settings.normalized();
        let shared = Arc::new(Shared::new(settings));
        let mut engine = Self {
            bus: SoundBus::new(settings),
            watcher: AudioWatcher::new(),
            tx: None,
            shared,
            _stream: None,
        };

        let (tx, rx) = sync_channel::<SoundId>(COMMAND_CAPACITY);
        // Third-party drivers occasionally panic on exotic endpoint configs.
        // Contain that here so audio can never take the game down.
        let started = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            start_stream(engine.shared.clone(), rx)
        }));
        match started {
            Ok(Ok(stream)) => {
                engine.tx = Some(tx);
                engine._stream = Some(stream);
            }
            Ok(Err(err)) => {
                eprintln!("Genesis 2D: audio disabled ({err})");
            }
            Err(_) => {
                eprintln!("Genesis 2D: audio disabled (output device panicked during setup)");
            }
        }
        engine
    }

    pub fn available(&self) -> bool {
        self._stream.is_some() && self.tx.is_some() && !self.shared.failed.load(Ordering::Relaxed)
    }

    pub fn apply_settings(&mut self, settings: AudioSettings) {
        let settings = settings.normalized();
        self.shared
            .enabled
            .store(settings.enabled, Ordering::Relaxed);
        self.shared
            .volume
            .store(settings.volume.to_bits(), Ordering::Relaxed);
        self.shared
            .ambient
            .store(settings.ambient, Ordering::Relaxed);
        self.bus.set_enabled(settings.enabled);
        self.bus.set_volume(settings.volume);
    }

    pub fn reset_events(&mut self, counters: SimAudioCounters) {
        self.watcher.reset(counters);
    }

    /// Request a one-shot sound from the UI thread. Never blocks; when the
    /// command queue is full the sound is dropped rather than delaying a frame.
    pub fn play(&mut self, id: SoundId) {
        if !self.available() {
            return;
        }
        if !self.bus.request(id, now_ms()) {
            return;
        }
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(id);
        }
    }

    /// Diff simulation counters and play at most one cue per event category.
    pub fn observe(&mut self, counters: SimAudioCounters) {
        let events = self.watcher.poll(counters, now_ms(), &mut self.bus);
        if !self.available() {
            return;
        }
        if let Some(tx) = &self.tx {
            for id in events {
                let _ = tx.try_send(id);
            }
        }
    }
}

fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn start_stream(shared: Arc<Shared>, rx: Receiver<SoundId>) -> Result<cpal::Stream, String> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| "no default output device".to_string())?;
    let supported = device
        .default_output_config()
        .map_err(|err| format!("no output config: {err}"))?;
    let format = supported.sample_format();
    let config: cpal::StreamConfig = supported.into();

    let stream = match format {
        cpal::SampleFormat::F32 => build_stream::<f32>(&device, &config, shared, rx),
        cpal::SampleFormat::F64 => build_stream::<f64>(&device, &config, shared, rx),
        cpal::SampleFormat::I8 => build_stream::<i8>(&device, &config, shared, rx),
        cpal::SampleFormat::I16 => build_stream::<i16>(&device, &config, shared, rx),
        cpal::SampleFormat::I32 => build_stream::<i32>(&device, &config, shared, rx),
        cpal::SampleFormat::I64 => build_stream::<i64>(&device, &config, shared, rx),
        cpal::SampleFormat::U8 => build_stream::<u8>(&device, &config, shared, rx),
        cpal::SampleFormat::U16 => build_stream::<u16>(&device, &config, shared, rx),
        cpal::SampleFormat::U32 => build_stream::<u32>(&device, &config, shared, rx),
        cpal::SampleFormat::U64 => build_stream::<u64>(&device, &config, shared, rx),
        cpal::SampleFormat::I24 => build_stream::<cpal::I24>(&device, &config, shared, rx),
        cpal::SampleFormat::U24 => build_stream::<cpal::U24>(&device, &config, shared, rx),
        other => Err(format!("unsupported sample format {other:?}")),
    }?;

    stream
        .play()
        .map_err(|err| format!("could not start output stream: {err}"))?;
    Ok(stream)
}

fn build_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    shared: Arc<Shared>,
    rx: Receiver<SoundId>,
) -> Result<cpal::Stream, String>
where
    T: cpal::SizedSample + cpal::FromSample<f32>,
{
    use cpal::traits::DeviceTrait;

    let channels = (config.channels as usize).max(1);
    let sample_rate = config.sample_rate as f32;
    let callback_shared = shared.clone();
    let mut mixer = Mixer::new(shared.settings());

    let error_shared = shared;
    let error_fn = move |err| {
        if !error_shared.failed.swap(true, Ordering::Relaxed) {
            eprintln!("Genesis 2D: audio output stopped ({err}); continuing silently");
        }
    };

    let data_fn = move |data: &mut [T], _info: &cpal::OutputCallbackInfo| {
        mixer.set_settings(callback_shared.settings());
        loop {
            match rx.try_recv() {
                Ok(id) => {
                    mixer.trigger(id);
                }
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
            }
        }
        for frame in data.chunks_mut(channels) {
            let sample = mixer.next_sample(sample_rate);
            let out = T::from_sample(sample);
            for channel in frame.iter_mut() {
                *channel = out;
            }
        }
    };

    device
        .build_output_stream(config.clone(), data_fn, error_fn, None)
        .map_err(|err| format!("could not build output stream: {err}"))
}

// ---------------------------------------------------------------------------
// Tests (no audio device required)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn counters(births: u64, deaths: u64, wars: u64, launches: u64) -> SimAudioCounters {
        SimAudioCounters {
            births,
            deaths,
            wars,
            raids: 0,
            discoveries: 0,
            launches,
            completed_buildings: 0,
        }
    }

    #[test]
    fn bus_respects_mute_and_volume() {
        let mut bus = SoundBus::new(AudioSettings::default());
        assert!(bus.request(SoundId::UiClick, 0));

        let mut muted = SoundBus::new(AudioSettings {
            enabled: false,
            ..AudioSettings::default()
        });
        assert!(!muted.request(SoundId::UiClick, 0));
        assert_eq!(muted.pending_len(), 0);

        let mut quiet = SoundBus::new(AudioSettings {
            volume: 0.0,
            ..AudioSettings::default()
        });
        assert!(!quiet.request(SoundId::UiClick, 0));

        let mut loud = SoundBus::new(AudioSettings {
            volume: 9.0,
            ..AudioSettings::default()
        });
        assert!(loud.enabled());
        assert!(loud.request(SoundId::UiClick, 0));
    }

    #[test]
    fn bus_cooldown_suppresses_identical_spam() {
        let mut bus = SoundBus::new(AudioSettings::default());
        assert!(bus.request(SoundId::UiClick, 1_000));
        assert!(!bus.request(SoundId::UiClick, 1_000 + 10));
        assert!(!bus.request(SoundId::UiClick, 1_000 + 44));
        assert!(bus.request(SoundId::UiClick, 1_000 + 45));

        assert!(bus.request(SoundId::Launch, 1_000));
        assert!(!bus.request(SoundId::Launch, 1_300));
        assert!(bus.request(SoundId::Launch, 1_451));
    }

    #[test]
    fn bus_pending_queue_is_bounded() {
        let mut bus = SoundBus::new(AudioSettings::default());
        let mut queued = 0;
        let mut now = 10_000;
        for _ in 0..8 {
            for id in SoundId::ALL {
                if bus.request(id, now) {
                    queued += 1;
                }
            }
            now += 10_000;
        }
        assert_eq!(queued, MAX_PENDING_SOUNDS);
        assert_eq!(bus.pending_len(), MAX_PENDING_SOUNDS);
        assert!(!bus.request(SoundId::UiClick, now));
        while bus.pop().is_some() {}
        assert_eq!(bus.pending_len(), 0);
    }

    #[test]
    fn watcher_primes_then_emits_one_cue_per_event() {
        let mut bus = SoundBus::new(AudioSettings::default());
        let mut watcher = AudioWatcher::new();
        let base = counters(10, 5, 1, 0);
        assert!(watcher.poll(base, 0, &mut bus).is_empty());
        assert_eq!(bus.pending_len(), 0);

        let mut next = base;
        next.births += 1;
        next.wars += 1;
        next.launches += 1;
        let events = watcher.poll(next, 1_000, &mut bus);
        assert_eq!(events.len(), 3);
        assert!(events.contains(&SoundId::Birth));
        assert!(events.contains(&SoundId::WarRaid));
        assert!(events.contains(&SoundId::Launch));
        assert_eq!(watcher.last(), next);
    }

    #[test]
    fn watcher_ignores_unchanged_and_backwards_counters() {
        let mut bus = SoundBus::new(AudioSettings::default());
        let mut watcher = AudioWatcher::new();
        let base = counters(100, 40, 3, 2);
        watcher.reset(base);
        assert!(watcher.poll(base, 5_000, &mut bus).is_empty());
        let mut backwards = base;
        backwards.births = 10;
        backwards.launches = 0;
        assert!(watcher.poll(backwards, 6_000, &mut bus).is_empty());
        assert_eq!(watcher.last(), backwards);
    }

    #[test]
    fn watcher_reset_suppresses_load_burst() {
        let mut bus = SoundBus::new(AudioSettings::default());
        let mut watcher = AudioWatcher::new();
        let mature = SimAudioCounters {
            births: 90_000,
            deaths: 80_000,
            wars: 50,
            raids: 70,
            discoveries: 400,
            launches: 9,
            completed_buildings: 1_200,
        };
        watcher.reset(mature);
        assert!(watcher.poll(mature, 1_000, &mut bus).is_empty());
    }

    #[test]
    fn mixer_caps_concurrent_voices() {
        let mut mixer = Mixer::new(AudioSettings {
            ambient: false,
            ..AudioSettings::default()
        });
        for id in SoundId::ALL {
            for _ in 0..10 {
                mixer.trigger(id);
            }
        }
        assert!(mixer.active_voices() <= MAX_VOICES);
        assert!(mixer.active_voices() > 0);
    }

    #[test]
    fn mixer_prioritizes_launch_over_clicks() {
        let mut mixer = Mixer::new(AudioSettings {
            ambient: false,
            ..AudioSettings::default()
        });
        for _ in 0..MAX_VOICES {
            mixer.trigger(SoundId::UiClick);
        }
        assert!(mixer.trigger(SoundId::Launch));
        assert_eq!(mixer.active_voices(), MAX_VOICES);
        // The launch must still be audible: it replaced a click.
        let mut peak = 0.0_f32;
        for _ in 0..24_000 {
            peak = peak.max(mixer.next_sample(48_000.0).abs());
        }
        assert!(peak > 0.02, "launch was stolen by clicks (peak {peak})");
    }

    #[test]
    fn mixer_output_is_finite_and_bounded() {
        let mut mixer = Mixer::new(AudioSettings::default());
        for id in SoundId::ALL {
            mixer.trigger(id);
        }
        let mut peak = 0.0_f32;
        for _ in 0..(48_000 * 4) {
            let sample = mixer.next_sample(48_000.0);
            assert!(sample.is_finite());
            peak = peak.max(sample.abs());
        }
        assert!(peak <= 1.0);
        assert!(peak > 0.05, "procedural sounds were silent (peak {peak})");
        assert_eq!(mixer.active_voices(), 0, "voices must retire when finished");
    }

    #[test]
    fn mixed_volume_zero_is_silent_but_voices_retire() {
        let mut mixer = Mixer::new(AudioSettings {
            volume: 0.0,
            ..AudioSettings::default()
        });
        mixer.trigger(SoundId::Launch);
        let samples = (SoundId::Launch.duration() * 48_000.0) as usize + 2_000;
        for _ in 0..samples {
            assert_eq!(mixer.next_sample(48_000.0), 0.0);
        }
        assert_eq!(mixer.active_voices(), 0);
    }

    #[test]
    fn ambient_is_present_quiet_and_bounded() {
        let mut mixer = Mixer::new(AudioSettings {
            ambient: true,
            ..AudioSettings::default()
        });
        let mut peak = 0.0_f32;
        let mut energy = 0.0_f64;
        let samples = 48_000 * 8;
        for _ in 0..samples {
            let sample = mixer.next_sample(48_000.0);
            assert!(sample.is_finite());
            peak = peak.max(sample.abs());
            energy += (sample as f64) * (sample as f64);
        }
        let rms = (energy / samples as f64).sqrt();
        assert!(peak <= 0.25, "ambience too loud: {peak}");
        assert!(rms > 1e-4, "ambience should be audible but subtle: {rms}");
    }

    #[test]
    fn each_voice_is_finite_bounded_and_retires() {
        for id in SoundId::ALL {
            let mut mixer = Mixer::new(AudioSettings {
                ambient: false,
                ..AudioSettings::default()
            });
            assert!(mixer.trigger(id));
            let mut peak = 0.0_f32;
            let max_samples = (id.duration() * 48_000.0) as usize + 2_000;
            for _ in 0..max_samples {
                let sample = mixer.next_sample(48_000.0);
                assert!(sample.is_finite(), "{id:?} produced a non-finite sample");
                peak = peak.max(sample.abs());
            }
            assert!(peak > 0.005, "{id:?} was effectively silent");
            assert!(peak <= 1.0, "{id:?} clipped past full scale: {peak}");
            assert_eq!(mixer.active_voices(), 0, "{id:?} did not retire");
        }
    }
}
