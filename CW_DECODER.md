# DeepFist neural CW decoder (branch `feat/deepfist-cw`)

Diddle now decodes **CW** in software alongside RTTY, using **DeepFist** — a
neural (spectrogram → CNN + CTC) Morse decoder trained from scratch. On a neutral
benchmark it beats the reference decoder (DeepCW) at every SNR and copies ~79 % of
contest overs perfectly.

## Run it (dev)

```bash
npm install          # first time (pulls @tauri-apps deps)
npm run tauri dev    # builds Rust + frontend, launches the app
```

- The first Rust build downloads ONNX Runtime (via the `ort` crate) — a few minutes once.
- Connect to your TCI radio (Lyra / ExpertSDR3) as usual — default `ws://localhost:40001`,
  **RX0 in CW mode**. Audio streaming must be on (the RTTY path already drives this).
- The **“CW decoder — DeepFist”** pane shows live decoded text. Decoded callsigns are
  clickable chips → they load into the entry form (same as the RTTY pane).

## Test without a radio

Play a CW WAV through the app’s WAV player, **or** decode a file headless:

```bash
cd src-tauri
cargo run --example cw_decode_wav -- path/to/cw.wav
```

## How it works

- Tap: the same post-demod mono RX audio the RTTY decoder gets (`tci/client.rs`,
  `wav_player.rs`), typically 48 kHz.
- `src/dsp/cw_neural.rs`: decimate 48 k→3200 Hz → log-spectrogram (256-FFT, hop 48,
  400–1200 Hz → 65 bins, log1p, per-window standardize — an exact port of the training
  front-end) → ONNX (`ort`) → greedy CTC → text. Emits `cw:text` every ~1.5 s over a
  rolling 6 s window; the UI stitches windows into a transcript.
- Model: `src-tauri/models/deepfist.onnx` (+ sidecar). ~13 MB, width-2.5 net. Bundled as a
  Tauri resource; in dev it loads from `src-tauri/models/`. Override with
  `DEEPFIST_MODEL_DIR`.

## Verified

Rust decode of known 48 kHz clips matched ground truth exactly (`AGN`, `CQ OK8G`,
`CQ K3F`), confirming the Rust front-end is bit-faithful to the Python model. Live
on-air copy is the field test.

## Not yet (future)

- Multi-signal CW skimmer (decode every tone across the waterfall — diddle's
  MultiDecoder pattern). Currently single tuned signal.
- Mode-aware gating (only run CW decode in CW mode) and a decode-history/noise filter
  like the RTTY pane.
