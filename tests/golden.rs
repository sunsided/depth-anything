//! Compares the crate with the TensorFlow Lite reference kernels.

use depth_anything::nanoglia::{Arena, Encoding, Graph, Target};
use depth_anything::{Estimator, Frame, PixelFormat};

/// Working memory for the model. Its peak activations need about 2 MB.
const MEMORY: usize = 4 * 1024 * 1024;

/// Reads a file that `tools/convert.py` made.
fn read(name: &str) -> Vec<u8> {
    let path = format!("{}/models/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|error| panic!("{path}: {error}, run tools/convert.py"))
}

/// Copies bytes to a 16-byte boundary, which the inference engine requires for models.
fn aligned(bytes: &[u8]) -> Vec<u128> {
    bytes
        .chunks(16)
        .map(|chunk| {
            let mut block = [0; 16];
            block[..chunk.len()].copy_from_slice(chunk);
            u128::from_ne_bytes(block)
        })
        .collect()
}

#[test]
#[ignore = "needs the files in models/, which tools/convert.py makes"]
fn matches_reference_kernels() {
    let model = read("depthart_mnv4s_224_int8.tflite");
    let length = model.len();
    let model = aligned(&model);
    let model = &bytemuck::cast_slice::<u128, u8>(&model)[..length];
    let pixels = read("golden_frame.rgb");

    let mut memory = vec![0; MEMORY];
    let arena = Arena::new(&mut memory);
    let graph = Graph::load_in(&[model], Encoding::Autodetect, Target::Auto, &arena)
        .expect("the model loads");
    println!("{:?}", graph.memory_requirements());

    let mut estimator = Estimator::new(&graph, &arena).expect("the model is a depth model");
    let frame = Frame::new(&pixels, 224, 224, PixelFormat::Rgb888).expect("the frame is valid");
    let start = std::time::Instant::now();
    let depth = estimator.infer(&frame).expect("inference succeeds");
    println!("{:?}", start.elapsed());

    let expected = read("golden_depth.i8");
    let different = depth
        .iter()
        .zip(&expected)
        .filter(|(actual, expected)| **actual != expected.cast_signed())
        .count();
    assert_eq!((depth.len(), different), (expected.len(), 0));
}
