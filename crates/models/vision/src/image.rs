// SPDX-License-Identifier: Apache-2.0
//! JPEG, PNG and WebP bytes to resized RGB8 pixels.
//!
//! Colour is taken as stored: no ICC profile, gamma or EXIF orientation is applied. Grey is
//! copied to the three channels and alpha is dropped. A 16-bit PNG is resized at 16 bits and
//! narrowed afterwards.

use std::io::Cursor;

use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_core::result::DecodingResult;

/// The most memory a decoded image may take. A few kilobytes of file can claim a canvas of
/// gigabytes, and the bytes come from a client.
const MAX_DECODED_BYTES: usize = 512 << 20;

const RGB: usize = 3;

const UNKNOWN: &str = "not a JPEG, PNG or WebP image";
const TOO_LARGE: &str = "it would take more than 512 MiB decoded";
const DAMAGED: &str = "the PNG is cut short, or a chunk fails its checksum";

/// Why a client's bytes are not a [`DecodedImage`], in words for that client.
#[derive(Debug, PartialEq, Eq)]
pub struct BadImage(String);

impl std::fmt::Display for BadImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// A decoder's own reason.
impl<E: std::error::Error> From<E> for BadImage {
    fn from(reason: E) -> Self {
        Self(reason.to_string())
    }
}

fn bad(reason: &str) -> BadImage {
    BadImage(reason.into())
}

/// The length of one side of an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pixels(usize);

impl From<Pixels> for usize {
    fn from(side: Pixels) -> Self {
        side.0
    }
}

/// A decoded image: interleaved RGB rows, at the depth of its file.
pub struct DecodedImage {
    width: usize,
    height: usize,
    samples: Samples,
}

enum Samples {
    Eight(Vec<u8>),
    Sixteen(Vec<u16>),
}

impl DecodedImage {
    /// Decode a JPEG, PNG or WebP file, told apart by its first bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, BadImage> {
        match bytes {
            [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n', ..] => Self::png(bytes),
            [0xff, 0xd8, 0xff, ..] => Self::jpeg(bytes),
            [
                b'R',
                b'I',
                b'F',
                b'F',
                _,
                _,
                _,
                _,
                b'W',
                b'E',
                b'B',
                b'P',
                ..,
            ] => Self::webp(bytes),
            _ => Err(bad(UNKNOWN)),
        }
    }

    pub fn width(&self) -> Pixels {
        Pixels(self.width)
    }

    pub fn height(&self) -> Pixels {
        Pixels(self.height)
    }

    /// An image of one value.
    #[cfg(test)]
    pub(crate) fn flat(width: usize, height: usize, value: u8) -> Self {
        Self {
            width,
            height,
            samples: Samples::Eight(vec![value; width * height * RGB]),
        }
    }

    fn png(bytes: &[u8]) -> Result<Self, BadImage> {
        if !png_is_whole(bytes).unwrap_or(false) {
            return Err(bad(DAMAGED));
        }
        let mut decoder =
            zune_png::PngDecoder::new_with_options(ZCursor::new(bytes), any_dimensions());
        decoder.decode_headers()?;
        within_limit(decoder.output_buffer_size())?;
        let (width, height) = decoder.dimensions().ok_or_else(|| bad(UNKNOWN))?;
        let channels = decoder.colorspace().ok_or_else(|| bad(UNKNOWN))?;
        let samples = match decoder.decode()? {
            DecodingResult::U8(samples) => Samples::Eight(to_rgb(samples, channels)),
            DecodingResult::U16(samples) => Samples::Sixteen(to_rgb(samples, channels)),
            _ => return Err(bad(UNKNOWN)),
        };
        Ok(Self {
            width,
            height,
            samples,
        })
    }

    fn jpeg(bytes: &[u8]) -> Result<Self, BadImage> {
        let options = any_dimensions().set_strict_mode(false);
        let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), options);
        decoder.decode_headers()?;
        let channels = match decoder.input_colorspace() {
            Some(ColorSpace::Luma) => ColorSpace::Luma,
            _ => ColorSpace::RGB,
        };
        decoder.set_options(options.jpeg_set_out_colorspace(channels));
        within_limit(decoder.output_buffer_size())?;
        let (width, height) = decoder.dimensions().ok_or_else(|| bad(UNKNOWN))?;
        Ok(Self {
            width,
            height,
            samples: Samples::Eight(to_rgb(decoder.decode()?, channels)),
        })
    }

    fn webp(bytes: &[u8]) -> Result<Self, BadImage> {
        let mut decoder = image_webp::WebPDecoder::new(Cursor::new(bytes))?;
        let mut samples = vec![0; within_limit(decoder.output_buffer_size())?];
        decoder.read_image(&mut samples)?;
        let (width, height) = decoder.dimensions();
        let channels = if decoder.has_alpha() {
            ColorSpace::RGBA
        } else {
            ColorSpace::RGB
        };
        Ok(Self {
            width: width as usize,
            height: height as usize,
            samples: Samples::Eight(to_rgb(samples, channels)),
        })
    }

    /// The image at `width` x `height`, as interleaved RGB8.
    pub(crate) fn resize<F: Filter>(&self, width: usize, height: usize) -> Vec<u8> {
        let from = (self.width, self.height);
        match &self.samples {
            Samples::Eight(samples) => resize::<_, F>(samples, from, (width, height)),
            Samples::Sixteen(samples) => resize::<_, F>(samples, from, (width, height)),
        }
    }
}

/// The decoders' own cap on each side is lifted: [`MAX_DECODED_BYTES`] bounds the area.
fn any_dimensions() -> DecoderOptions {
    DecoderOptions::default()
        .set_max_width(usize::MAX)
        .set_max_height(usize::MAX)
}

fn within_limit(decoded_bytes: Option<usize>) -> Result<usize, BadImage> {
    decoded_bytes
        .filter(|&bytes| bytes <= MAX_DECODED_BYTES)
        .ok_or_else(|| bad(TOO_LARGE))
}

/// Whether a PNG's critical chunks, through IEND, are all there and match their checksums;
/// `None` if it is cut short. zune-png checks neither: it decodes what it has to a partial or
/// corrupted picture.
fn png_is_whole(bytes: &[u8]) -> Option<bool> {
    let (_signature, mut rest) = bytes.split_first_chunk::<8>()?;
    loop {
        let (length, after) = rest.split_first_chunk::<4>()?;
        let (kind, _) = after.split_first_chunk::<4>()?;
        let (chunk, after) =
            after.split_at_checked(kind.len() + u32::from_be_bytes(*length) as usize)?;
        let (checksum, after) = after.split_first_chunk::<4>()?;
        let critical = kind[0].is_ascii_uppercase();
        if critical && crc32fast::hash(chunk) != u32::from_be_bytes(*checksum) {
            return Some(false);
        }
        if kind == b"IEND" {
            return Some(true);
        }
        rest = after;
    }
}

fn to_rgb<S: Copy>(samples: Vec<S>, channels: ColorSpace) -> Vec<S> {
    match channels.num_components() {
        RGB => samples,
        // Grey, or grey and alpha.
        n @ (1 | 2) => samples.chunks_exact(n).flat_map(|p| [p[0]; RGB]).collect(),
        n => samples
            .chunks_exact(n)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect(),
    }
}

/// One channel of one pixel, at the depth of its file.
trait Sample: Copy + Into<f32> {
    /// The nearest sample to a filtered value.
    fn nearest(value: f32) -> Self;
    fn to_u8(self) -> u8;
}

impl Sample for u8 {
    fn nearest(value: f32) -> Self {
        value.round() as u8
    }

    fn to_u8(self) -> u8 {
        self
    }
}

impl Sample for u16 {
    fn nearest(value: f32) -> Self {
        value.round() as u16
    }

    /// `self * 255 / 65535`, rounded to nearest.
    fn to_u8(self) -> u8 {
        ((u32::from(self) + 128) / 257) as u8
    }
}

/// A resampling kernel.
pub(crate) trait Filter {
    /// How far the kernel reaches from its centre, in pixels.
    const SUPPORT: f32;
    fn weight(distance: f32) -> f32;
}

/// Bilinear.
pub(crate) struct Triangle;

impl Filter for Triangle {
    const SUPPORT: f32 = 1.0;

    fn weight(distance: f32) -> f32 {
        (1.0 - distance.abs()).max(0.0)
    }
}

/// Bicubic, with a = -0.5.
pub(crate) struct CatmullRom;

impl Filter for CatmullRom {
    const SUPPORT: f32 = 2.0;

    fn weight(distance: f32) -> f32 {
        let a = distance.abs();
        let sixths = if a < 1.0 {
            9.0 * a.powi(3) - 15.0 * a.powi(2) + 6.0
        } else if a < 2.0 {
            -3.0 * a.powi(3) + 15.0 * a.powi(2) - 24.0 * a + 12.0
        } else {
            0.0
        };
        sixths / 6.0
    }
}

/// The source pixels one output pixel is made of, along one axis.
struct Window {
    first: usize,
    weights: Vec<f32>,
}

/// The windows of every output pixel along an axis resized `from` -> `to` pixels. Scaling
/// down widens the kernel by the scale, so that every source pixel counts.
fn windows<F: Filter>(from: usize, to: usize) -> Vec<Window> {
    let ratio = from as f32 / to as f32;
    let scale = ratio.max(1.0);
    let reach = F::SUPPORT * scale;
    (0..to)
        .map(|out| {
            let centre = (out as f32 + 0.5) * ratio;
            let first = ((centre - reach).floor().max(0.0) as usize).min(from - 1);
            let end = ((centre + reach).ceil() as usize).clamp(first + 1, from);
            // A pixel's own centre is half a pixel past its index.
            let centre = centre - 0.5;
            let mut weights: Vec<f32> = (first..end)
                .map(|i| F::weight((i as f32 - centre) / scale))
                .collect();
            let sum: f32 = weights.iter().sum();
            weights.iter_mut().for_each(|w| *w /= sum);
            Window { first, weights }
        })
        .collect()
}

/// Resample interleaved RGB from `(width, height)` to `(width, height)`: down each column,
/// then along each row, rounding once at the end.
fn resize<S: Sample, F: Filter>(
    samples: &[S],
    from: (usize, usize),
    to: (usize, usize),
) -> Vec<u8> {
    if from == to {
        return samples.iter().map(|s| s.to_u8()).collect();
    }
    let stride = from.0 * RGB;
    let columns = windows::<F>(from.0, to.0);
    let mut row = vec![0.0f32; stride];
    let mut out = Vec::with_capacity(to.0 * to.1 * RGB);
    for Window { first, weights } in windows::<F>(from.1, to.1) {
        row.fill(0.0);
        for (source, weight) in samples[first * stride..].chunks_exact(stride).zip(weights) {
            for (sum, &sample) in row.iter_mut().zip(source) {
                *sum += sample.into() * weight;
            }
        }
        for Window { first, weights } in &columns {
            let mut pixel = [0.0f32; RGB];
            for (source, weight) in row.as_chunks::<RGB>().0[*first..].iter().zip(weights) {
                for c in 0..RGB {
                    pixel[c] += source[c] * weight;
                }
            }
            out.extend(pixel.map(|value| S::nearest(value).to_u8()));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const RGBA8_PNG: &[u8] = include_bytes!("../tests/images/rgba8.png");
    const GREY16_PNG: &[u8] = include_bytes!("../tests/images/grey16.png");
    const RGB_JPEG: &[u8] = include_bytes!("../tests/images/rgb.jpg");
    const GREY_JPEG: &[u8] = include_bytes!("../tests/images/grey.jpg");
    const RGBA8_WEBP: &[u8] = include_bytes!("../tests/images/rgba8.webp");

    // The 9x7 images above at 3x8, by the `image` crate (0.25.10): `resize_exact`, `to_rgb8`.
    // The JPEGs are as zune-jpeg 0.5.15 decodes them: another version may round differently.
    const RGBA8_TRIANGLE: [u8; 72] = [
        66, 103, 140, 127, 164, 115, 102, 139, 176, 131, 116, 153, 140, 131, 106, 139, 124, 135,
        114, 131, 102, 116, 135, 96, 113, 130, 113, 108, 109, 104, 113, 134, 133, 123, 106, 115,
        136, 95, 118, 127, 148, 136, 135, 118, 99, 158, 109, 104, 142, 144, 102, 109, 146, 95, 145,
        124, 91, 151, 85, 117, 89, 114, 139, 132, 137, 78, 142, 122, 131, 152, 125, 98,
    ];
    const RGBA8_CATMULL_ROM: [u8; 72] = [
        65, 103, 140, 125, 164, 117, 100, 139, 177, 136, 111, 160, 142, 129, 100, 148, 123, 136,
        114, 136, 95, 114, 136, 87, 112, 135, 111, 105, 106, 97, 109, 131, 139, 122, 105, 121, 136,
        87, 123, 130, 155, 136, 137, 116, 102, 162, 109, 108, 149, 156, 92, 99, 146, 92, 151, 123,
        83, 152, 79, 125, 77, 108, 141, 127, 134, 82, 142, 122, 130, 159, 129, 92,
    ];
    const GREY16_TRIANGLE: [u8; 72] = [
        34, 34, 34, 109, 109, 109, 184, 184, 184, 66, 66, 66, 140, 140, 140, 164, 164, 164, 100,
        100, 100, 174, 174, 174, 120, 120, 120, 133, 133, 133, 192, 192, 192, 88, 88, 88, 167, 167,
        167, 152, 152, 152, 80, 80, 80, 191, 191, 191, 89, 89, 89, 96, 96, 96, 174, 174, 174, 78,
        78, 78, 130, 130, 130, 76, 76, 76, 87, 87, 87, 162, 162, 162,
    ];
    const GREY16_CATMULL_ROM: [u8; 72] = [
        28, 28, 28, 108, 108, 108, 190, 190, 190, 60, 60, 60, 145, 145, 145, 164, 164, 164, 94, 94,
        94, 183, 183, 183, 119, 119, 119, 130, 130, 130, 209, 209, 209, 81, 81, 81, 171, 171, 171,
        160, 160, 160, 69, 69, 69, 204, 204, 204, 80, 80, 80, 90, 90, 90, 184, 184, 184, 70, 70,
        70, 134, 134, 134, 75, 75, 75, 81, 81, 81, 168, 168, 168,
    ];
    const RGB_TRIANGLE: [u8; 72] = [
        35, 2, 122, 111, 3, 120, 188, 3, 122, 37, 30, 130, 113, 31, 128, 190, 31, 130, 35, 67, 134,
        112, 67, 132, 188, 67, 132, 31, 103, 131, 108, 103, 128, 184, 103, 128, 31, 137, 127, 107,
        137, 124, 183, 137, 124, 36, 173, 127, 112, 173, 124, 189, 174, 124, 42, 208, 130, 118,
        208, 127, 194, 209, 128, 41, 233, 131, 117, 233, 129, 193, 233, 129,
    ];
    const RGB_CATMULL_ROM: [u8; 72] = [
        30, 1, 122, 111, 2, 119, 193, 1, 122, 33, 29, 131, 113, 29, 128, 195, 29, 130, 30, 67, 135,
        112, 68, 133, 194, 67, 133, 26, 103, 131, 107, 103, 129, 189, 103, 128, 25, 137, 126, 106,
        137, 123, 188, 137, 123, 31, 173, 126, 112, 174, 124, 194, 174, 123, 38, 209, 131, 119,
        210, 127, 200, 210, 128, 35, 234, 131, 117, 234, 128, 198, 234, 129,
    ];
    const GREY_TRIANGLE: [u8; 72] = [
        25, 25, 25, 80, 80, 80, 136, 136, 136, 33, 33, 33, 89, 89, 89, 144, 144, 144, 44, 44, 44,
        99, 99, 99, 155, 155, 155, 55, 55, 55, 110, 110, 110, 165, 165, 165, 65, 65, 65, 120, 120,
        120, 176, 176, 176, 77, 77, 77, 132, 132, 132, 187, 187, 187, 88, 88, 88, 143, 143, 143,
        198, 198, 198, 95, 95, 95, 150, 150, 150, 205, 205, 205,
    ];
    const GREY_CATMULL_ROM: [u8; 72] = [
        21, 21, 21, 80, 80, 80, 139, 139, 139, 29, 29, 29, 88, 88, 88, 147, 147, 147, 41, 41, 41,
        99, 99, 99, 158, 158, 158, 51, 51, 51, 110, 110, 110, 169, 169, 169, 61, 61, 61, 120, 120,
        120, 179, 179, 179, 73, 73, 73, 132, 132, 132, 191, 191, 191, 84, 84, 84, 143, 143, 143,
        202, 202, 202, 91, 91, 91, 150, 150, 150, 209, 209, 209,
    ];

    #[track_caller]
    fn check(file: &[u8], triangle: [u8; 72], catmull_rom: [u8; 72]) {
        let image = DecodedImage::decode(file).unwrap();
        assert_eq!((image.width(), image.height()), (Pixels(9), Pixels(7)));
        assert_eq!(image.resize::<Triangle>(3, 8), triangle);
        assert_eq!(image.resize::<CatmullRom>(3, 8), catmull_rom);
    }

    #[test]
    fn pixels_match_the_image_crate() {
        check(RGBA8_PNG, RGBA8_TRIANGLE, RGBA8_CATMULL_ROM);
        check(RGBA8_WEBP, RGBA8_TRIANGLE, RGBA8_CATMULL_ROM);
        check(GREY16_PNG, GREY16_TRIANGLE, GREY16_CATMULL_ROM);
        check(RGB_JPEG, RGB_TRIANGLE, RGB_CATMULL_ROM);
        check(GREY_JPEG, GREY_TRIANGLE, GREY_CATMULL_ROM);
    }

    #[test]
    fn a_damaged_png_is_refused() {
        for end in 8..RGBA8_PNG.len() {
            let cut = DecodedImage::decode(&RGBA8_PNG[..end]);
            assert_eq!(cut.err(), Some(bad(DAMAGED)), "cut at {end}");
        }
        for at in 8..RGBA8_PNG.len() {
            let mut flipped = RGBA8_PNG.to_vec();
            flipped[at] ^= 1;
            assert!(DecodedImage::decode(&flipped).is_err(), "flipped at {at}");
        }
    }

    #[test]
    fn a_canvas_past_the_limit_is_refused() {
        let mut bomb = RGBA8_PNG.to_vec();
        // IHDR: its type at 12, width and height after it, its checksum at 29.
        bomb[16..24].copy_from_slice(&[0, 1, 0, 0, 0, 1, 0, 0]);
        let checksum = crc32fast::hash(&bomb[12..29]).to_be_bytes();
        bomb[29..33].copy_from_slice(&checksum);
        assert_eq!(DecodedImage::decode(&bomb).err(), Some(bad(TOO_LARGE)));
    }
}
