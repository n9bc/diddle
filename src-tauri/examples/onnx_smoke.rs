// Smoke test: load the bundled DeepFist ONNX model and run one dummy inference.
// Proves the `ort` crate builds + ONNX Runtime loads on this machine before we
// wire the real CW decoder.
//
// Run:
//   cargo run --example onnx_smoke

use ort::session::Session;
use ort::value::Tensor;

fn main() -> ort::Result<()> {
    let model_path = concat!(env!("CARGO_MANIFEST_DIR"), "/models/deepfist.onnx");
    println!("loading {model_path}");
    let mut session = Session::builder()?.commit_from_file(model_path)?;

    println!("  {} input(s), {} output(s)", session.inputs().len(), session.outputs().len());

    // Dummy spectrogram [batch=1, 1, freq=65, time=401] of zeros.
    let (b, c, f, t) = (1usize, 1usize, 65usize, 401usize);
    let data = vec![0f32; b * c * f * t];
    let input = Tensor::from_array(([b, c, f, t], data))?;
    let outputs = session.run(ort::inputs!["spectrogram" => input])?;
    let (shape, _) = outputs["log_probs"].try_extract_tensor::<f32>()?;
    println!("inference OK -> log_probs shape {shape:?}");
    Ok(())
}
