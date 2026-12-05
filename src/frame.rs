//! Camera frames and their bilinear resampling.

use crate::Error;

/// The memory layout of one pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// Three bytes: red, green, blue.
    Rgb888,
    /// Two bytes, high byte first, as OV2640 and similar sensors send them.
    Rgb565,
}

impl PixelFormat {
    /// The number of bytes of one pixel.
    const fn bytes(self) -> usize {
        match self {
            Self::Rgb888 => 3,
            Self::Rgb565 => 2,
        }
    }
}

/// A borrowed camera frame with rows from top to bottom and no padding.
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a> {
    /// Exactly `width * height` pixels in `format`.
    pixels: &'a [u8],
    /// Pixels per row, never zero.
    width: u16,
    /// Number of rows, never zero.
    height: u16,
    /// The layout of each pixel.
    format: PixelFormat,
}

impl<'a> Frame<'a> {
    /// Wraps a pixel buffer.
    ///
    /// # Errors
    ///
    /// [`Error::FrameSize`] if a dimension is zero or `pixels` has the wrong length.
    pub fn new(
        pixels: &'a [u8],
        width: u16,
        height: u16,
        format: PixelFormat,
    ) -> Result<Self, Error> {
        let expected = usize::from(width)
            .checked_mul(usize::from(height))
            .and_then(|count| count.checked_mul(format.bytes()));

        if width == 0 || height == 0 || expected != Some(pixels.len()) {
            return Err(Error::FrameSize);
        }

        Ok(Self {
            pixels,
            width,
            height,
            format,
        })
    }

    /// The number of columns and rows.
    pub(crate) const fn size(&self) -> (u16, u16) {
        (self.width, self.height)
    }

    /// Interpolates the RGB color between the four pixels around a position.
    pub(crate) fn sample(&self, x: Position, y: Position) -> [u8; 3] {
        let (top_left, top_right) = (self.pixel(x.low, y.low), self.pixel(x.high, y.low));
        let (low_left, low_right) = (self.pixel(x.low, y.high), self.pixel(x.high, y.high));

        core::array::from_fn(|channel| {
            let top = x.mix(top_left[channel].into(), top_right[channel].into());
            let low = x.mix(low_left[channel].into(), low_right[channel].into());
            let rounded = (y.mix(top, low) + (1 << 15)) >> 16;

            u8::try_from(rounded).expect("a weighted mean of bytes is a byte")
        })
    }

    /// Reads one pixel as RGB888. `x` and `y` come from a [`Position`] inside this frame.
    fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let start = (y * usize::from(self.width) + x) * self.format.bytes();
        let bytes = &self.pixels[start..start + self.format.bytes()];

        match self.format {
            PixelFormat::Rgb888 => [bytes[0], bytes[1], bytes[2]],
            PixelFormat::Rgb565 => expand_rgb565(bytes[0], bytes[1]),
        }
    }
}

/// Expands RGB565 to RGB888, so that full intensity stays full intensity.
const fn expand_rgb565(high: u8, low: u8) -> [u8; 3] {
    let red = high >> 3;
    let green = ((high & 0b111) << 3) | (low >> 5);
    let blue = low & 0b1_1111;

    [
        (red << 3) | (red >> 2),
        (green << 2) | (green >> 4),
        (blue << 3) | (blue >> 2),
    ]
}

/// A position between two source pixels on one axis.
#[derive(Clone, Copy)]
pub(crate) struct Position {
    /// The index of the nearer-to-zero pixel.
    low: usize,
    /// The index of the other pixel, equal to `low` at the border.
    high: usize,
    /// The weight of `high` in 1/256, from 0 to 255.
    weight: u32,
}

impl Position {
    /// Maps the center of target pixel `index` of `target` pixels to an axis of `source` pixels.
    ///
    /// `index` must be less than `target`, and `source` must not be zero.
    pub(crate) fn new(index: u16, target: u16, source: u16) -> Self {
        let center = (2 * u64::from(index) + 1) * u64::from(source) * 128 / u64::from(target);
        let offset = center.saturating_sub(128);
        let last = usize::from(source) - 1;
        let low = usize::try_from(offset >> 8).map_or(last, |low| low.min(last));

        Self {
            low,
            high: (low + 1).min(last),
            weight: u32::from(offset.to_le_bytes()[0]),
        }
    }

    /// Blends two values. The result is 256 times larger than the inputs.
    const fn mix(self, low: u32, high: u32) -> u32 {
        low * (256 - self.weight) + high * self.weight
    }
}

#[cfg(test)]
mod tests {
    use super::{Frame, PixelFormat, Position};

    /// Resamples a row of gray RGB888 pixels to `target` pixels.
    fn resample<const N: usize>(row: &[u8], target: u16) -> [u8; N] {
        let width = u16::try_from(row.len() / 3).expect("test rows are short");
        let frame = Frame::new(row, width, 1, PixelFormat::Rgb888).expect("valid test frame");
        let y = Position::new(0, 1, 1);

        core::array::from_fn(|x| {
            let x = u16::try_from(x).expect("test rows are short");
            frame.sample(Position::new(x, target, width), y)[0]
        })
    }

    #[test]
    fn same_size_keeps_pixels() {
        assert_eq!(
            resample(&[0, 0, 0, 90, 90, 90, 255, 255, 255], 3),
            [0, 90, 255]
        );
    }

    #[test]
    fn resize_interpolates_between_pixel_centers() {
        assert_eq!(resample(&[0, 0, 0, 200, 200, 200], 4), [0, 50, 150, 200]);
        assert_eq!(resample(&[0, 0, 0, 200, 200, 200], 1), [100]);
    }

    #[test]
    fn rgb565_expands_to_full_range() {
        let pixels = [0xF8, 0x00, 0x07, 0xE0, 0x00, 0x1F, 0xFF, 0xFF];
        let frame = Frame::new(&pixels, 4, 1, PixelFormat::Rgb565).expect("valid test frame");

        let colors: [_; 4] = core::array::from_fn(|x| frame.pixel(x, 0));
        assert_eq!(colors, [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255; 3]]);
    }

    #[test]
    fn wrong_buffer_size_is_an_error() {
        assert!(Frame::new(&[0; 11], 2, 2, PixelFormat::Rgb888).is_err());
        assert!(Frame::new(&[0; 13], 2, 2, PixelFormat::Rgb888).is_err());
        assert!(Frame::new(&[], 0, 2, PixelFormat::Rgb888).is_err());
    }
}
