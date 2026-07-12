// Offline end-to-end check of the DeepFist CW decoder: decode WAV file(s) via
// the same CwEngine the live path uses (decimate -> spectrogram -> ONNX -> CTC).
//
// Run:
//   cargo run --example cw_decode_wav -- file1.wav file2.wav ...

use std::env;
use std::path::PathBuf;

use diddle_lib::dsp::CwEngine;
use hound::WavReader;

fn main() {
    let model_dir = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/models"));
    let mut eng = CwEngine::load(&model_dir).expect("load model");

    for path in env::args().skip(1) {
        let mut r = WavReader::open(&path).expect("open wav");
        let spec = r.spec();
        let raw: Vec<f32> = match (spec.bits_per_sample, spec.sample_format) {
            (16, hound::SampleFormat::Int) => r
                .samples::<i16>()
                .filter_map(Result::ok)
                .map(|s| s as f32 / 32_768.0)
                .collect(),
            (32, hound::SampleFormat::Float) => {
                r.samples::<f32>().filter_map(Result::ok).collect()
            }
            _ => {
                eprintln!("{path}: unsupported format");
                continue;
            }
        };
        // downmix to mono (take channel 0)
        let mono: Vec<f32> = if spec.channels > 1 {
            raw.iter().step_by(spec.channels as usize).copied().collect()
        } else {
            raw
        };
        let text = eng.decode_clip(&mono, spec.sample_rate).unwrap_or_default();
        println!("{path}  ({} Hz) -> {text:?}", spec.sample_rate);
    }
}
