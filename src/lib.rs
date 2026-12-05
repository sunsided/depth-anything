//! Monocular depth inference for cheap cameras, without `std` or a heap.
//!
//! The crate runs a fully int8 `.tflite` depth model on one camera frame at a time. The caller
//! supplies the model bytes and the working memory. `tools/convert.py` makes a suitable model.
//!
//! The output is relative: a larger value is nearer, but the values have no unit, and their scale
//! changes from frame to frame.
//!
//! The build compiles C kernels. It needs a C compiler and a `string.h` for the target.
//!
//! ```no_run
//! use depth_anything::nanoglia::{Arena, Encoding, Graph, Target};
//! use depth_anything::{Estimator, Frame, PixelFormat};
//!
//! # fn run(model: &[u8], memory: &mut [u8], pixels: &[u8]) -> Result<(), depth_anything::Error> {
//! let arena = Arena::new(memory);
//! let graph = Graph::load_in(&[model], Encoding::Autodetect, Target::Auto, &arena)?;
//! let mut estimator = Estimator::new(&graph, &arena)?;
//!
//! let frame = Frame::new(pixels, 320, 240, PixelFormat::Rgb565)?;
//! let depth: &[i8] = estimator.infer(&frame)?;
//! # Ok(())
//! # }
//! ```

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs, clippy::missing_docs_in_private_items, clippy::pedantic)]

mod estimator;
mod frame;

pub use estimator::Estimator;
pub use frame::{Frame, PixelFormat};
pub use nanoglia;

/// A reason why the crate cannot estimate depth.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Error {
    /// The frame has no pixels, or its buffer length does not match its dimensions.
    FrameSize,
    /// The model does not map one int8 RGB image to one int8 depth map of the same size.
    UnsupportedModel,
    /// The inference engine rejected the model or the memory.
    Engine(nanoglia::Error),
}

impl From<nanoglia::Error> for Error {
    fn from(error: nanoglia::Error) -> Self {
        Self::Engine(error)
    }
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::FrameSize => f.write_str("the frame buffer does not match its dimensions"),
            Self::UnsupportedModel => f.write_str("the model is not an int8 depth model"),
            Self::Engine(error) => write!(f, "the inference engine failed: {error:?}"),
        }
    }
}

impl core::error::Error for Error {}
