//! Runs the depth model on one stored photo, and checks the result against the reference.
//!
//! The files in `models/` come from `tools/convert.py`.

#![no_std]
#![no_main]

use core::mem::MaybeUninit;
use core::ops::ControlFlow;

use depth_anything::nanoglia::{self, Arena, Encoding, Graph, Observer, OpInfo, Target};
use depth_anything::{Estimator, Frame, PixelFormat};
use esp_backtrace as _;
use esp_hal::clock::CpuClock;
use esp_hal::psram::{Psram, PsramConfig};
use esp_hal::time::Instant;
use esp_println::println;

esp_bootloader_esp_idf::esp_app_desc!();

/// Puts the model on the boundary that the inference engine requires.
#[repr(C, align(16))]
struct Aligned<T: ?Sized>(T);

/// The int8 model, which stays in flash.
static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!(
    "../../../models/depthart_mnv4s_224_int8.tflite"
));

/// A 224x224 RGB888 photo.
static PHOTO: &[u8] = include_bytes!("../../../models/golden_frame.rgb");

/// The depth map of [`PHOTO`] from the TensorFlow Lite reference kernels.
static EXPECTED: &[u8] = include_bytes!("../../../models/golden_depth.i8");

/// Prints the time of each operator.
struct Profiler {
    /// When the current operator started.
    start: Instant,
}

impl Observer for Profiler {
    fn before(&mut self, _: &OpInfo<'_>) -> ControlFlow<()> {
        self.start = Instant::now();

        ControlFlow::Continue(())
    }

    fn after(&mut self, op: &OpInfo<'_>, _: &nanoglia::Result<()>) {
        let time = self.start.elapsed().as_micros();
        println!("{:3} {:28} {time:8} us", op.index(), op.kernel_name());
    }
}

/// Starts the PSRAM and measures one inference.
#[esp_hal::main]
fn main() -> ! {
    let peripherals = esp_hal::init(esp_hal::Config::default().with_cpu_clock(CpuClock::max()));
    let psram = Psram::new(peripherals.PSRAM, PsramConfig::default());
    let (start, length) = psram.raw_parts();
    println!("PSRAM: {length} bytes");
    assert!(length > 0, "the board has no usable PSRAM");

    // SAFETY: the driver mapped `length` bytes at `start`, and nothing else uses the PSRAM.
    let memory =
        unsafe { core::slice::from_raw_parts_mut(start.cast::<MaybeUninit<u8>>(), length) };
    let arena = Arena::new_uninit(memory);

    match run(&arena) {
        Ok(different) => println!("bytes that differ from the reference: {different}"),
        Err(error) => println!("error: {error}"),
    }

    loop {
        core::hint::spin_loop();
    }
}

/// Estimates the depth of the photo, and counts the values that differ from the reference.
fn run<'a>(arena: &'a Arena<'a>) -> Result<usize, depth_anything::Error> {
    let graph = Graph::load_in(&[&MODEL.0], Encoding::Autodetect, Target::Auto, arena)?;
    let mut estimator = Estimator::new(&graph, arena)?;
    println!("arena: {} bytes", arena.used());

    let frame = Frame::new(PHOTO, 224, 224, PixelFormat::Rgb888)?;
    let mut profiler = Profiler {
        start: Instant::now(),
    };

    let start = Instant::now();
    let depth = estimator.infer_with(&frame, &mut profiler)?;
    println!("total: {} ms", start.elapsed().as_millis());

    let pairs = depth.iter().zip(EXPECTED);

    Ok(pairs
        .filter(|(actual, expected)| **actual != expected.cast_signed())
        .count())
}
