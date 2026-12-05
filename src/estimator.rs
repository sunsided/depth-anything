//! The depth model and its input preparation.

use nanoglia::{Arena, DataType, ExecutionContext, Graph, Observer, Quantization};

use crate::frame::Position;
use crate::{Error, Frame};

/// The mean of each RGB channel in the training data, for values from 0 to 1.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];

/// The standard deviation of each RGB channel in the training data.
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Estimates one depth map per camera frame.
#[derive(Debug)]
pub struct Estimator<'a> {
    /// The model state. Inference does not allocate.
    context: ExecutionContext<'a, 'a, &'a Arena<'a>, &'a Arena<'a>>,
    /// The quantized model input for each value of each RGB channel.
    tables: [[i8; 256]; 3],
    /// Columns of the model input and of the depth map.
    width: u16,
    /// Rows of the model input and of the depth map.
    height: u16,
}

impl<'a> Estimator<'a> {
    /// Prepares a loaded model. `arena` must have room for one execution context.
    ///
    /// # Errors
    ///
    /// - [`Error::UnsupportedModel`] if the model is not an int8 image-to-depth model.
    /// - [`Error::Engine`] if the arena is too small.
    pub fn new(graph: &'a Graph<'a, &'a Arena<'a>>, arena: &'a Arena<'a>) -> Result<Self, Error> {
        let input = graph.input(0)?;
        let output = graph.output(0)?;

        let &[1, height, width, 3] = input.dims.as_slice() else {
            return Err(Error::UnsupportedModel);
        };

        let is_int8 = input.dtype == DataType::I8 && output.dtype == DataType::I8;

        if !is_int8 || output.dims.as_slice() != [1, height, width, 1] {
            return Err(Error::UnsupportedModel);
        }

        Ok(Self {
            context: graph.init_execution_context_in(arena)?,
            tables: quantization_tables(&input.quant)?,
            width: u16::try_from(width).map_err(|_| Error::UnsupportedModel)?,
            height: u16::try_from(height).map_err(|_| Error::UnsupportedModel)?,
        })
    }

    /// The columns and rows of the depth map.
    #[must_use]
    pub const fn size(&self) -> (u16, u16) {
        (self.width, self.height)
    }

    /// Estimates the depth of a frame, stretched to the [`size`](Self::size) of the model.
    ///
    /// The result has one value per pixel, row by row. A larger value is nearer.
    ///
    /// # Errors
    ///
    /// [`Error::Engine`] if the inference engine fails.
    pub fn infer(&mut self, frame: &Frame<'_>) -> Result<&[i8], Error> {
        self.infer_with(frame, &mut ())
    }

    /// Does the same as [`infer`](Self::infer), and calls `observer` around each operator.
    ///
    /// # Errors
    ///
    /// [`Error::Engine`] if the inference engine fails.
    pub fn infer_with(
        &mut self,
        frame: &Frame<'_>,
        observer: &mut impl Observer,
    ) -> Result<&[i8], Error> {
        self.write_input(frame)?;
        self.context.compute_with(observer)?;

        Ok(self.context.output(0)?.as_slice()?)
    }

    /// Resizes, normalizes and quantizes the frame into the model input.
    fn write_input(&mut self, frame: &Frame<'_>) -> Result<(), Error> {
        let (source_width, source_height) = frame.size();
        let mut input = self.context.input_mut(0)?;
        let rows = input
            .as_mut_slice::<i8>()?
            .chunks_exact_mut(usize::from(self.width) * 3);

        for (row, y) in rows.zip(0..self.height) {
            let y = Position::new(y, self.height, source_height);

            for (pixel, x) in row.as_chunks_mut::<3>().0.iter_mut().zip(0..self.width) {
                let color = frame.sample(Position::new(x, self.width, source_width), y);

                for ((value, table), channel) in pixel.iter_mut().zip(&self.tables).zip(color) {
                    *value = table[usize::from(channel)];
                }
            }
        }

        Ok(())
    }
}

/// Precomputes the normalized and quantized form of every channel value.
fn quantization_tables(quantization: &Quantization<'_>) -> Result<[[i8; 256]; 3], Error> {
    let (Some(scale), Some(zero_point)) =
        (quantization.scale.get(0), quantization.zero_point.get(0))
    else {
        return Err(Error::UnsupportedModel);
    };

    let zero_point = i8::try_from(zero_point).map_err(|_| Error::UnsupportedModel)?;

    Ok(core::array::from_fn(|channel| {
        let mut value = 0_u8;

        core::array::from_fn(|_| {
            let normalized = (f32::from(value) / 255.0 - MEAN[channel]) / STD[channel];
            value = value.wrapping_add(1);

            quantize(normalized / scale + f32::from(zero_point))
        })
    }))
}

/// Rounds to the nearest `i8` and clamps values out of range.
fn quantize(value: f32) -> i8 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the cast clamps to 0..=255 and truncates, which rounds after the 0.5 offset"
    )]
    let shifted = (value + 128.5) as u8;

    shifted.wrapping_sub(128).cast_signed()
}
