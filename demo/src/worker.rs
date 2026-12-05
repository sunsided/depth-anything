//! Camera capture and depth inference, outside the UI thread.

use std::error::Error;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::{Duration, Instant};

use depth_anything::nanoglia::{Arena, Encoding, Graph, Target};
use depth_anything::{Estimator, Frame, PixelFormat};
use eframe::egui::{Color32, ColorImage, Context};
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat, RequestedFormatType, Resolution};
use nokhwa::{Buffer, Camera};

/// Working memory for the model, which needs about 2.2 MB.
const MEMORY: usize = 4 * 1024 * 1024;

/// Colors from far to near.
const PALETTE: [[f32; 3]; 5] = [
    [0.0, 0.0, 4.0],
    [87.0, 16.0, 110.0],
    [188.0, 55.0, 84.0],
    [249.0, 142.0, 9.0],
    [252.0, 255.0, 164.0],
];

/// Puts the model on the boundary that the inference engine requires.
#[repr(C, align(16))]
struct Aligned<T: ?Sized>(T);

/// The int8 depth model.
static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!(
    "../../models/depthart_mnv4s_224_int8.tflite"
));

/// A new view, or the reason why the worker stopped.
pub type Update = Result<View, String>;

/// One processed camera frame.
pub struct View {
    /// The camera image.
    pub camera: ColorImage,
    /// The colored depth map, in the size of the model output.
    pub depth: ColorImage,
    /// The duration of resize and inference.
    pub time: Duration,
}

/// Starts capture and inference. Each update repaints the window.
pub fn start(camera: u32, ctx: Context) -> Receiver<Update> {
    let (sender, updates) = channel();
    let (frame_sender, frames) = channel();

    let errors = sender.clone();
    let repaint = ctx.clone();
    thread::spawn(move || {
        if let Err(error) = capture(camera, &frame_sender) {
            report(&errors, &repaint, Err(error.to_string()));
        }
    });

    thread::spawn(move || {
        if let Err(error) = estimate(&frames, |view| report(&sender, &ctx, Ok(view))) {
            report(&sender, &ctx, Err(error.to_string()));
        }
    });

    updates
}

/// Sends an update and wakes the window. A closed window needs no update.
fn report(sender: &Sender<Update>, ctx: &Context, update: Update) {
    if sender.send(update).is_ok() {
        ctx.request_repaint();
    }
}

/// Selects MJPG, because `nokhwa` cannot open a camera whose current format it does not know.
///
/// The Microsoft `LifeCam` Studio starts with such a format. The driver keeps the selection.
#[cfg(target_os = "linux")]
fn select_mjpg(camera: u32) -> std::io::Result<()> {
    use v4l::video::Capture;

    let device = v4l::Device::new(usize::try_from(camera).map_err(std::io::Error::other)?)?;
    device.set_format(&v4l::Format::new(640, 480, v4l::FourCC::new(b"MJPG")))?;

    Ok(())
}

/// Reads camera frames until the receiver is gone.
fn capture(camera: u32, frames: &Sender<Buffer>) -> Result<(), Box<dyn Error>> {
    let size = RequestedFormatType::HighestResolution(Resolution::new(640, 480));
    let format = RequestedFormat::new::<RgbFormat>(size);

    #[cfg(target_os = "linux")]
    select_mjpg(camera)?;

    let mut camera = Camera::new(CameraIndex::Index(camera), format)?;
    camera.open_stream()?;

    while frames.send(camera.frame()?).is_ok() {}

    Ok(())
}

/// Estimates the depth of the newest frame, again and again, until the camera stops.
fn estimate(frames: &Receiver<Buffer>, mut show: impl FnMut(View)) -> Result<(), Box<dyn Error>> {
    let mut memory = vec![0; MEMORY];
    let arena = Arena::new(&mut memory);
    let graph = Graph::load_in(&[&MODEL.0], Encoding::Autodetect, Target::Auto, &arena)
        .map_err(depth_anything::Error::from)?;
    let mut estimator = Estimator::new(&graph, &arena)?;
    let size = <[u16; 2]>::from(estimator.size()).map(usize::from);

    while let Ok(first) = frames.recv() {
        let image = frames
            .try_iter()
            .last()
            .unwrap_or(first)
            .decode_image::<RgbFormat>()?;
        let (width, height) = (
            u16::try_from(image.width())?,
            u16::try_from(image.height())?,
        );

        let start = Instant::now();
        let frame = Frame::new(image.as_raw(), width, height, PixelFormat::Rgb888)?;
        let depth = estimator.infer(&frame)?;
        let time = start.elapsed();

        show(View {
            camera: ColorImage::from_rgb([width.into(), height.into()], image.as_raw()),
            depth: ColorImage::new(size, colorize(depth)),
            time,
        });
    }

    Ok(())
}

/// Colors a depth map. The farthest and nearest values of the frame span the palette.
fn colorize(depth: &[i8]) -> Vec<Color32> {
    let min = f32::from(depth.iter().copied().min().unwrap_or(0));
    let max = f32::from(depth.iter().copied().max().unwrap_or(0));
    let range = (max - min).max(1.0);

    depth
        .iter()
        .map(|&value| color((f32::from(value) - min) / range))
        .collect()
}

/// Interpolates the palette at a position from 0 to 1.
fn color(position: f32) -> Color32 {
    let scaled = position * 4.0;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the position is between 0 and 1, so the index is between 0 and 3"
    )]
    let index = (scaled as usize).min(PALETTE.len() - 2);
    #[expect(clippy::cast_precision_loss, reason = "the index is at most 3")]
    let weight = scaled - index as f32;

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a blend of palette values is between 0 and 255"
    )]
    let [red, green, blue] = core::array::from_fn(|channel| {
        let (low, high) = (PALETTE[index][channel], PALETTE[index + 1][channel]);
        (low + (high - low) * weight).round() as u8
    });

    Color32::from_rgb(red, green, blue)
}
