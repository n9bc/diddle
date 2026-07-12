//! DeepFist neural CW decoder.
//!
//! Live RX audio (mono, typically 48 kHz from TCI) -> decimate to 3200 Hz ->
//! log-magnitude spectrogram -> ONNX (CNN + CTC) -> greedy CTC decode -> text.
//!
//! The front-end **exactly** mirrors `deepfist/features/spectrogram.py`:
//! reflect-pad N_FFT/2, periodic Hann-256, hop 48, rFFT, |.|, bins 32..97
//! (400-1200 Hz -> 65 bins), log1p, then per-window standardize (unbiased std).
//! Getting this bit-for-bit right is what makes the ONNX weights valid live.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager};

use ort::session::Session;
use ort::value::Tensor;

const SR: usize = 3200; // canonical model input rate
const N_FFT: usize = 256;
const HOP: usize = 48;
const BAND_LO: usize = 32; // ceil(400 / (3200/256))
const BAND_HI: usize = 97; // floor(1200 / (3200/256)) + 1  (exclusive)
const BAND_LO_HZ: f32 = 400.0;
const BAND_HI_HZ: f32 = 1200.0;
const FREQ_BINS: usize = BAND_HI - BAND_LO; // 65

const WINDOW: usize = 6 * SR; // 19200 samples (6 s) — matches training clip length
const DECODE_EVERY: usize = SR * 3 / 2; // re-decode every ~1.5 s of new audio
const MIN_DECODE: usize = SR; // need >=1 s buffered before first decode

// CW tuning-indicator: emit a narrow-band spectrum + the locked tone ~6x/s.
const TUNE_EVERY: usize = SR / 6; // ~167 ms of new audio between cw:tune frames
const TUNE_WIN: usize = TONE_NFFT; // analysis window for the tune FFT
const TUNE_BINS: usize = 96; // display bins across the CW band
const HOLD_TRACK_HZ: f32 = 40.0; // in Hold mode, follow signal drift within ±this

// ------------------------------------------------ shared CW tuning/lock control
/// Thread-safe knobs shared between the ipc command handler and the streaming
/// decoder in the audio loop (mirrors `RttyTunable`). Controls which signal the
/// conditioner locks onto: follow the strongest peak, or hold a chosen tone.
pub struct CwControl {
    follow_max: AtomicBool, // true = snap to loudest; false = hold `locked_chz`
    locked_chz: AtomicU32,  // held/tracked tone in centi-Hz (Hz*100); 0 = unset
}

impl Default for CwControl {
    fn default() -> Self {
        // Default Hold: lock the signal you're on so louder QRM can't steal it.
        Self { follow_max: AtomicBool::new(false), locked_chz: AtomicU32::new(0) }
    }
}

impl CwControl {
    pub fn follow_max(&self) -> bool {
        self.follow_max.load(Ordering::Relaxed)
    }
    pub fn locked_hz(&self) -> f32 {
        self.locked_chz.load(Ordering::Relaxed) as f32 / 100.0
    }
    fn set_locked_hz(&self, hz: f32) {
        self.locked_chz.store((hz * 100.0).round() as u32, Ordering::Relaxed);
    }
    /// Set from the UI: Follow-strongest, or Hold on a specific tone (click-to-lock).
    pub fn set_lock(&self, follow_max: bool, tone_hz: Option<f32>) {
        self.follow_max.store(follow_max, Ordering::Relaxed);
        if let Some(hz) = tone_hz {
            self.set_locked_hz(hz);
        }
    }
}

/// One tuning-indicator frame for the CW spectrum strip (serialized to `cw:tune`).
#[derive(Serialize, Clone)]
pub struct CwTuneFrame {
    pub bins: Vec<f32>, // normalized 0..1 magnitudes across [lo_hz, hi_hz]
    pub lo_hz: f32,
    pub hi_hz: f32,
    pub tone_hz: f32,   // the tone the decoder is locked onto
    pub target_hz: f32, // canonical pitch the decoder re-centers to (600)
    pub level: f32,     // peak magnitude — signal-present / strength
    pub follow_max: bool,
}

// ---------------------------------------------------------------- decimator
/// Streaming anti-alias low-pass + integer decimation (in_rate -> 3200 Hz).
struct Decimator {
    taps: Vec<f32>,
    hist: VecDeque<f32>,
    phase: usize,
    factor: usize,
}

impl Decimator {
    fn new(in_rate: u32) -> Self {
        let factor = ((in_rate as usize) / SR).max(1); // 15 for 48 kHz
        let n = 121usize;
        let m = (n - 1) as f32 / 2.0;
        let fc = 1440.0 / in_rate as f32; // normalized cutoff (~0.9 * out Nyquist)
        let pi = std::f32::consts::PI;
        let mut taps = vec![0f32; n];
        let mut sum = 0.0f32;
        for i in 0..n {
            let x = i as f32 - m;
            let sinc = if x.abs() < 1e-9 {
                2.0 * fc
            } else {
                (2.0 * pi * fc * x).sin() / (pi * x)
            };
            let w = 0.54 - 0.46 * (2.0 * pi * i as f32 / (n as f32 - 1.0)).cos(); // Hamming
            taps[i] = sinc * w;
            sum += taps[i];
        }
        for t in taps.iter_mut() {
            *t /= sum; // unity DC gain
        }
        Self {
            taps,
            hist: VecDeque::from(vec![0f32; n]),
            phase: 0,
            factor,
        }
    }

    fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        for &s in input {
            self.hist.pop_front();
            self.hist.push_back(s);
            self.phase += 1;
            if self.phase >= self.factor {
                self.phase = 0;
                let mut acc = 0.0f32;
                for (t, h) in self.taps.iter().zip(self.hist.iter()) {
                    acc += t * h;
                }
                out.push(acc);
            }
        }
    }
}

// -------------------------------------------------------------- spectrogram
struct SpectrogramFE {
    fft: Arc<dyn Fft<f32>>,
    hann: Vec<f32>,
}

impl SpectrogramFE {
    fn new() -> Self {
        let fft = FftPlanner::new().plan_fft_forward(N_FFT);
        let pi = std::f32::consts::PI;
        // periodic Hann (divisor N, matches torch.hann_window default)
        let hann = (0..N_FFT)
            .map(|n| 0.5 - 0.5 * (2.0 * pi * n as f32 / N_FFT as f32).cos())
            .collect();
        Self { fft, hann }
    }

    /// audio @ 3200 Hz -> row-major [FREQ_BINS, T] standardized spectrogram + T.
    fn compute(&self, audio: &[f32]) -> (Vec<f32>, usize) {
        let pad = N_FFT / 2;
        let padded = reflect_pad(audio, pad);
        if padded.len() < N_FFT {
            return (Vec::new(), 0);
        }
        let n_frames = 1 + (padded.len() - N_FFT) / HOP;
        let mut spec = vec![0f32; FREQ_BINS * n_frames]; // [F, T]
        let mut buf = vec![Complex32::new(0.0, 0.0); N_FFT];
        for f in 0..n_frames {
            let start = f * HOP;
            for i in 0..N_FFT {
                buf[i] = Complex32::new(padded[start + i] * self.hann[i], 0.0);
            }
            self.fft.process(&mut buf);
            for (k, bin) in (BAND_LO..BAND_HI).enumerate() {
                spec[k * n_frames + f] = (1.0 + buf[bin].norm()).ln(); // log1p|.|
            }
        }
        // per-window standardize: (x - mean) / (std + 1e-6), unbiased std (N-1)
        let total = (FREQ_BINS * n_frames) as f32;
        let mean = spec.iter().sum::<f32>() / total;
        let var = spec.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / (total - 1.0);
        let denom = var.sqrt() + 1e-6;
        for x in spec.iter_mut() {
            *x = (*x - mean) / denom;
        }
        (spec, n_frames)
    }
}

/// numpy/torch-style reflect pad (mirror around edge sample, no edge repeat).
fn reflect_pad(x: &[f32], pad: usize) -> Vec<f32> {
    let n = x.len();
    if n <= pad {
        return x.to_vec();
    }
    let mut out = Vec::with_capacity(n + 2 * pad);
    for i in (1..=pad).rev() {
        out.push(x[i]);
    }
    out.extend_from_slice(x);
    for i in 1..=pad {
        out.push(x[n - 1 - i]);
    }
    out
}

// ------------------------------------------------------------- front-end (DSP)
/// fldigi-inspired CW conditioner: AGC + tone AFC + matched narrow bandpass +
/// re-center to a fixed pitch. Isolates ONE CW signal from a busy passband and
/// normalizes level, so the neural model sees a clean, consistent tone.
struct Conditioner {
    tone_fft: Arc<dyn Fft<f32>>,
}

const TONE_NFFT: usize = 4096;
const OUT_PITCH: f32 = 600.0;
const COND_BW_HZ: f32 = 90.0;

impl Conditioner {
    fn new() -> Self {
        Self { tone_fft: FftPlanner::new().plan_fft_forward(TONE_NFFT) }
    }

    /// FFT the tail of `audio` and return the CW-band magnitude spectrum
    /// aggregated into `TUNE_BINS` display bins (normalized 0..1), plus the
    /// dominant tone (Hz) and its raw magnitude (signal level). Used both by
    /// the conditioner (tone AFC) and the `cw:tune` indicator.
    fn analyze(&self, audio: &[f32]) -> (Vec<f32>, f32, f32) {
        let m = TONE_NFFT.min(audio.len());
        let off = audio.len() - m; // analyze the most recent samples
        let mut buf = vec![Complex32::new(0.0, 0.0); TONE_NFFT];
        for i in 0..m {
            buf[i] = Complex32::new(audio[off + i], 0.0);
        }
        self.tone_fft.process(&mut buf);
        let bin_hz = SR as f32 / TONE_NFFT as f32;
        let lo = ((BAND_LO_HZ / bin_hz).floor() as usize).max(1);
        let hi = ((BAND_HI_HZ / bin_hz).ceil() as usize).min(TONE_NFFT / 2);
        let mut best = lo;
        let mut bv = 0.0f32;
        for b in lo..hi {
            let mag = buf[b].norm();
            if mag > bv {
                bv = mag;
                best = b;
            }
        }
        // Aggregate [400,1200) Hz into TUNE_BINS peak-normalized display bins.
        let mut bins = vec![0f32; TUNE_BINS];
        let span = (hi - lo).max(1) as f32;
        for b in lo..hi {
            let idx = (((b - lo) as f32 / span) * TUNE_BINS as f32) as usize;
            let idx = idx.min(TUNE_BINS - 1);
            bins[idx] = bins[idx].max(buf[b].norm());
        }
        let norm = bv.max(1e-9);
        for v in bins.iter_mut() {
            *v /= norm;
        }
        (bins, best as f32 * bin_hz, bv)
    }

    /// Dominant CW tone in 400..1200 Hz (Hz).
    fn detect_tone(&self, audio: &[f32]) -> f32 {
        self.analyze(audio).1
    }

    fn condition(&self, audio: &[f32]) -> Vec<f32> {
        let tone = self.detect_tone(audio);
        self.condition_at(audio, tone)
    }

    /// Isolate + normalize the signal at a GIVEN tone (Hz). Same DSP as
    /// `condition`, but the caller supplies the tone so Hold mode can lock onto
    /// a chosen signal instead of always snapping to the loudest.
    fn condition_at(&self, audio: &[f32], tone: f32) -> Vec<f32> {
        let n = audio.len();
        if n < TONE_NFFT {
            return audio.to_vec();
        }
        let sr = SR as f32;
        let pi = std::f32::consts::PI;
        // 1. AGC — unit RMS (removes wild live-audio scale).
        let rms = (audio.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt() + 1e-9;
        // 2. tone AFC — supplied by the caller (locked/tracked).
        // 3. downconvert to baseband + two cascaded 1-pole LPFs (matched-ish);
        //    incremental phasor rotation avoids large-argument trig error.
        let alpha = 1.0 - (-2.0 * pi * (COND_BW_HZ * 0.5) / sr).exp();
        let (ds, dc) = (-2.0 * pi * tone / sr).sin_cos(); // per-step down-rotation
        let (us, uc) = (2.0 * pi * OUT_PITCH / sr).sin_cos(); // per-step up-rotation
        let (mut pr, mut pj) = (1.0f32, 0.0f32); // downconvert phasor
        let (mut ur, mut uj) = (1.0f32, 0.0f32); // upconvert phasor
        let (mut b_i, mut b_q, mut c_i, mut c_q) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut out = vec![0f32; n];
        for k in 0..n {
            let s = audio[k] / rms;
            let (di, dq) = (s * pr, s * pj); // baseband sample (I, Q)
            b_i += alpha * (di - b_i);
            b_q += alpha * (dq - b_q);
            c_i += alpha * (b_i - c_i);
            c_q += alpha * (b_q - c_q);
            out[k] = c_i * ur - c_q * uj; // re-center at OUT_PITCH, real part
            // advance phasors (rotate by the per-step angle)
            let (npr, npj) = (pr * dc - pj * ds, pr * ds + pj * dc);
            pr = npr;
            pj = npj;
            let (nur, nuj) = (ur * uc - uj * us, ur * us + uj * uc);
            ur = nur;
            uj = nuj;
        }
        let peak = out.iter().fold(0f32, |m, &v| m.max(v.abs())) + 1e-9;
        for v in out.iter_mut() {
            *v /= peak;
        }
        out
    }
}

// ------------------------------------------------------- decode core (UI-free)
/// Model session + tokens + spectrogram front-end. Decodes 3200 Hz audio to text;
/// no Tauri / streaming state, so it's directly testable from an example or test.
pub struct CwEngine {
    session: Session,
    tokens: Vec<String>,
    fe: SpectrogramFE,
    cond: Conditioner,
}

impl CwEngine {
    pub fn load(model_dir: &Path) -> ort::Result<Self> {
        let onnx = model_dir.join("deepfist.onnx");
        tracing::info!("CwEngine: loading model {}", onnx.display());
        let session = Session::builder()?.commit_from_file(&onnx)?;
        let tokens = load_tokens(&model_dir.join("deepfist.onnx.json"));
        Ok(Self {
            session,
            tokens,
            fe: SpectrogramFE::new(),
            cond: Conditioner::new(),
        })
    }

    /// Narrow-band spectrum + dominant tone + level for the tuning indicator.
    pub fn analyze(&self, audio: &[f32]) -> (Vec<f32>, f32, f32) {
        self.cond.analyze(audio)
    }

    /// Decode a window of 3200 Hz audio to text (auto tone lock).
    pub fn decode_3200(&mut self, audio: &[f32]) -> Option<String> {
        let tone = self.cond.detect_tone(audio);
        self.decode_3200_at(audio, tone)
    }

    /// Decode a window, isolating the signal at a GIVEN tone (Hz).
    pub fn decode_3200_at(&mut self, audio: &[f32], tone: f32) -> Option<String> {
        // fldigi-style front-end: isolate + normalize one CW signal first.
        let conditioned = self.cond.condition_at(audio, tone);
        let (spec, t) = self.fe.compute(&conditioned);
        if t == 0 {
            return None;
        }
        let input = Tensor::from_array(([1usize, 1, FREQ_BINS, t], spec)).ok()?;
        let outputs = self.session.run(ort::inputs!["spectrogram" => input]).ok()?;
        // log_probs: [time_out, batch=1, class]
        let (shape, data) = outputs["log_probs"].try_extract_tensor::<f32>().ok()?;
        let t_out = shape[0] as usize;
        let classes = shape[2] as usize;
        let ids = greedy_ctc(data, t_out, classes);
        Some(ids.into_iter().map(|i| self.tokens[i].as_str()).collect())
    }

    /// Decode a whole clip at an arbitrary input rate (decimates to 3200 first).
    pub fn decode_clip(&mut self, audio: &[f32], in_rate: u32) -> Option<String> {
        let mut decim = Decimator::new(in_rate);
        let mut a3200 = Vec::new();
        decim.process(audio, &mut a3200);
        self.decode_3200(&a3200)
    }
}

// ------------------------------------------------------------ streaming decoder
pub struct CwNeural {
    engine: CwEngine,
    decim: Decimator,
    buf: VecDeque<f32>, // rolling 3200 Hz window
    tmp: Vec<f32>,      // scratch for decimator output
    new_since_decode: usize,
    new_since_tune: usize,
    ctrl: Arc<CwControl>,
    app: AppHandle,
}

impl CwNeural {
    pub fn new(in_rate: u32, app: AppHandle, ctrl: Arc<CwControl>) -> ort::Result<Self> {
        let model_dir = resolve_model_dir(&app);
        Ok(Self {
            engine: CwEngine::load(&model_dir)?,
            decim: Decimator::new(in_rate),
            buf: VecDeque::with_capacity(WINDOW),
            tmp: Vec::new(),
            new_since_decode: 0,
            new_since_tune: 0,
            ctrl,
            app,
        })
    }

    /// Resolve the tone to lock onto this tick from the control + detected peak,
    /// updating the shared lock so the UI and decode agree. Follow-max snaps to
    /// the loudest; Hold keeps the locked tone but tracks it as the signal drifts.
    fn resolve_tone(&self, peak_tone: f32, level: f32) -> f32 {
        let present = level > 1e-4;
        if self.ctrl.follow_max() {
            if present {
                self.ctrl.set_locked_hz(peak_tone);
            }
            return self.ctrl.locked_hz().max(1.0);
        }
        // Hold: seed on first use, then follow drift within a narrow window.
        let locked = self.ctrl.locked_hz();
        if locked < 1.0 {
            self.ctrl.set_locked_hz(peak_tone);
            return peak_tone.max(1.0);
        }
        if present && (peak_tone - locked).abs() <= HOLD_TRACK_HZ {
            self.ctrl.set_locked_hz(peak_tone);
            return peak_tone;
        }
        locked
    }

    /// Feed mono RX audio at the configured input rate.
    pub fn push_audio(&mut self, input: &[f32]) {
        self.tmp.clear();
        self.decim.process(input, &mut self.tmp);
        let produced = self.tmp.len();
        for &s in self.tmp.iter() {
            if self.buf.len() == WINDOW {
                self.buf.pop_front();
            }
            self.buf.push_back(s);
        }
        self.new_since_decode += produced;
        self.new_since_tune += produced;

        // Tuning indicator: emit the narrow-band spectrum + locked tone often.
        if self.new_since_tune >= TUNE_EVERY && self.buf.len() >= TUNE_WIN {
            self.new_since_tune = 0;
            let window: Vec<f32> = self.buf.iter().copied().collect();
            let (bins, peak_tone, level) = self.engine.analyze(&window);
            let tone = self.resolve_tone(peak_tone, level);
            let _ = self.app.emit(
                "cw:tune",
                CwTuneFrame {
                    bins,
                    lo_hz: BAND_LO_HZ,
                    hi_hz: BAND_HI_HZ,
                    tone_hz: tone,
                    target_hz: OUT_PITCH,
                    level,
                    follow_max: self.ctrl.follow_max(),
                },
            );
        }

        if self.new_since_decode >= DECODE_EVERY && self.buf.len() >= MIN_DECODE {
            self.new_since_decode = 0;
            let window: Vec<f32> = self.buf.iter().copied().collect();
            let tone = self.ctrl.locked_hz().max(1.0);
            if let Some(text) = self.engine.decode_3200_at(&window, tone) {
                let _ = self.app.emit("cw:text", text);
            }
        }
    }
}

/// greedy CTC: argmax per frame, drop blanks (id 0), collapse repeats.
fn greedy_ctc(logits: &[f32], t: usize, classes: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut prev = usize::MAX;
    for ti in 0..t {
        let row = &logits[ti * classes..ti * classes + classes];
        let mut best = 0usize;
        let mut bv = row[0];
        for c in 1..classes {
            if row[c] > bv {
                bv = row[c];
                best = c;
            }
        }
        if best != prev {
            if best != 0 {
                out.push(best);
            }
            prev = best;
        }
    }
    out
}

/// Resolve the directory holding `deepfist.onnx` (+ sidecar): explicit env
/// override, then the bundled resource dir (release), then the crate's `models/`
/// (dev / `cargo run`).
fn resolve_model_dir(app: &AppHandle) -> PathBuf {
    if let Ok(d) = std::env::var("DEEPFIST_MODEL_DIR") {
        let p = PathBuf::from(d);
        if p.join("deepfist.onnx").exists() {
            return p;
        }
    }
    if let Ok(res) = app.path().resource_dir() {
        let p = res.join("models");
        if p.join("deepfist.onnx").exists() {
            return p;
        }
    }
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/models"))
}

/// Load the token table from the ONNX sidecar; falls back to a built-in table.
fn load_tokens(sidecar: &Path) -> Vec<String> {
    if let Ok(txt) = std::fs::read_to_string(sidecar) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
            if let Some(arr) = v.get("tokens").and_then(|t| t.as_array()) {
                let toks: Vec<String> = arr
                    .iter()
                    .filter_map(|t| t.as_str().map(|s| if s == "<blank>" { "".into() } else { s.to_string() }))
                    .collect();
                if toks.len() > 1 {
                    return toks;
                }
            }
        }
    }
    // fallback: 48-class table (blank rendered as empty)
    let mut t: Vec<String> = vec!["".into(), " ".into()];
    t.extend("ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890.,?/=+-@".chars().map(|c| c.to_string()));
    t.push("<SK>".into());
    t.push("<KN>".into());
    t
}
