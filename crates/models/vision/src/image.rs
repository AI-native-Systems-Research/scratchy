// SPDX-License-Identifier: Apache-2.0
//! JPEG, PNG and WebP bytes to resized RGB8 pixels.
//!
//! Colour is taken as stored: no ICC profile, gamma or EXIF orientation is applied. Grey is
//! copied to the three channels and alpha is dropped. A 16-bit PNG is resized at 16 bits and
//! narrowed afterwards.

use std::io::Cursor;

use zune_core::bit_depth::BitDepth;
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_inflate::{DecodeStatus, StreamingDecoder};

/// The most memory a decoded image may take. A few kilobytes of file can claim a canvas of
/// gigabytes, and the bytes come from a client.
const MAX_DECODED_BYTES: usize = 512 << 20;

const RGB: usize = 3;

const UNKNOWN: &str = "not a JPEG, PNG or WebP image";
const TOO_LARGE: &str = "it would take more than 512 MiB decoded";
const DAMAGED: &str = "the PNG is damaged or cut short";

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

/// A decoded image: interleaved rows, with the channels and depth of its file.
pub struct DecodedImage {
    width: usize,
    height: usize,
    /// Grey, grey and alpha, RGB, or RGB and alpha: 1 to 4.
    channels: usize,
    samples: Samples,
}

enum Samples {
    Eight(Vec<u8>),
    /// Big-endian pairs, as PNG stores them.
    Sixteen(Vec<u8>),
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
            channels: RGB,
            samples: Samples::Eight(vec![value; width * height * RGB]),
        }
    }

    fn png(bytes: &[u8]) -> Result<Self, BadImage> {
        let (header, data) = png_data(bytes).ok_or_else(|| bad(DAMAGED))?;
        // Compressed text and colour profiles are skipped, not inflated: nothing reads them.
        let options = any_dimensions().inflate_set_limit(0);
        let mut decoder = zune_png::PngDecoder::new_with_options(ZCursor::new(bytes), options);
        decoder.decode_headers()?;
        within_limit(decoder.output_buffer_size())?;
        let (width, height) = decoder.dimensions().ok_or_else(|| bad(UNKNOWN))?;
        // An animation's first frame may cover part of the canvas only.
        let whole = decoder
            .frame_info()
            .is_some_and(|frame| (frame.width, frame.height) == (width, height));
        if !whole || !inflates_to(&data, png_data_size(header)) {
            return Err(bad(DAMAGED));
        }
        let channels = decoder.colorspace().ok_or_else(|| bad(UNKNOWN))?;
        let samples = decoder.decode_raw()?;
        Ok(Self {
            width,
            height,
            channels: channels.num_components(),
            samples: match decoder.depth() {
                Some(BitDepth::Sixteen) => Samples::Sixteen(samples),
                _ => Samples::Eight(samples),
            },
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
            channels: channels.num_components(),
            samples: Samples::Eight(decoder.decode()?),
        })
    }

    fn webp(bytes: &[u8]) -> Result<Self, BadImage> {
        let mut decoder = image_webp::WebPDecoder::new(Cursor::new(bytes))?;
        let mut samples = vec![0; within_limit(decoder.output_buffer_size())?];
        decoder.read_image(&mut samples)?;
        let (width, height) = decoder.dimensions();
        Ok(Self {
            width: width as usize,
            height: height as usize,
            channels: if decoder.has_alpha() { 4 } else { RGB },
            samples: Samples::Eight(samples),
        })
    }

    /// The image at `width` x `height`, as interleaved RGB8.
    pub(crate) fn resize<F: Filter>(&self, width: usize, height: usize) -> Vec<u8> {
        let to = (width, height);
        match &self.samples {
            Samples::Eight(samples) => self.resize_samples::<_, F>(samples, to),
            Samples::Sixteen(samples) => {
                self.resize_samples::<_, F>(samples.as_chunks::<2>().0, to)
            }
        }
    }

    fn resize_samples<S: Sample, F: Filter>(&self, samples: &[S], to: (usize, usize)) -> Vec<u8> {
        let from = (self.width, self.height);
        match self.channels {
            1 => resize::<S, F, 1>(samples, from, to),
            2 => resize::<S, F, 2>(samples, from, to),
            RGB => resize::<S, F, RGB>(samples, from, to),
            _ => resize::<S, F, 4>(samples, from, to),
        }
    }
}

/// The decoders' own cap on each side is lifted: `within_limit` bounds the area.
fn any_dimensions() -> DecoderOptions {
    DecoderOptions::default()
        .set_max_width(usize::MAX)
        .set_max_height(usize::MAX)
}

/// What an IHDR chunk holds.
type PngHeader = [u8; 13];

/// A PNG's header and compressed pixels: its first run of IDAT chunks. `None` if a critical chunk up to
/// there is cut short or fails its checksum, which zune-png does not check.
fn png_data(bytes: &[u8]) -> Option<(&PngHeader, Vec<u8>)> {
    let header = bytes.get(12..)?.strip_prefix(b"IHDR")?.first_chunk()?;
    let (_signature, mut rest) = bytes.split_first_chunk::<8>()?;
    let mut data = Vec::new();
    loop {
        let (length, after) = rest.split_first_chunk::<4>()?;
        let (kind, _) = after.split_first_chunk::<4>()?;
        if kind != b"IDAT" && !data.is_empty() {
            return Some((header, data));
        }
        let (chunk, after) =
            after.split_at_checked(kind.len() + u32::from_be_bytes(*length) as usize)?;
        let (checksum, after) = after.split_first_chunk::<4>()?;
        let critical = kind[0].is_ascii_uppercase();
        if critical && crc32fast::hash(chunk) != u32::from_be_bytes(*checksum) {
            return None;
        }
        if kind == b"IDAT" {
            data.extend_from_slice(&chunk[kind.len()..]);
        }
        rest = after;
    }
}

/// The inflated size of a PNG's pixels: a filter byte and the packed samples for each row, of
/// the image or of its seven Adam7 passes.
fn png_data_size(header: &PngHeader) -> usize {
    let [
        w0,
        w1,
        w2,
        w3,
        h0,
        h1,
        h2,
        h3,
        depth,
        color,
        _,
        _,
        interlaced,
    ] = *header;
    let width = u32::from_be_bytes([w0, w1, w2, w3]) as usize;
    let height = u32::from_be_bytes([h0, h1, h2, h3]) as usize;
    let channels = match color {
        2 => 3,
        4 => 2,
        6 => 4,
        // Grey, or an index into the palette.
        _ => 1,
    };
    let size = |width: usize, height: usize| match width {
        0 => 0,
        _ => height * (1 + (width * channels * usize::from(depth)).div_ceil(8)),
    };
    // Each pass's first column and row, and its steps between them.
    const ADAM7: [[usize; 4]; 7] = [
        [0, 0, 8, 8],
        [4, 0, 8, 8],
        [0, 4, 4, 8],
        [2, 0, 4, 4],
        [0, 2, 2, 4],
        [1, 0, 2, 2],
        [0, 1, 1, 2],
    ];
    match interlaced {
        0 => size(width, height),
        _ => ADAM7
            .iter()
            .map(|[x, y, dx, dy]| {
                size(
                    width.saturating_sub(*x).div_ceil(*dx),
                    height.saturating_sub(*y).div_ceil(*dy),
                )
            })
            .sum(),
    }
}

/// Whether a zlib stream holds at least `size` bytes. zune-png does not say: it leaves the
/// rows a short stream is missing black.
fn inflates_to(zlib: &[u8], size: usize) -> bool {
    /// How far back a match may copy from.
    const WINDOW: usize = 32 << 10;
    let [method, flags, deflate @ ..] = zlib else {
        return false;
    };
    let header = u16::from_be_bytes([*method, *flags]);
    let (is_deflate, has_dictionary) = (method & 0x0f == 8, flags & 0x20 != 0);
    if !is_deflate || has_dictionary || !header.is_multiple_of(31) {
        return false;
    }
    let mut decoder = StreamingDecoder::new();
    let mut out = vec![0; 4 * WINDOW];
    loop {
        let status = decoder.decode_chunk(deflate, true, &mut out);
        if decoder.decoded_bytes() >= size {
            return true;
        }
        let end = decoder.current_dest_offset();
        match status {
            DecodeStatus::NeedsMoreOutput { .. } if end > WINDOW => {
                out.copy_within(end - WINDOW..end, 0);
                decoder.slide_window(end - WINDOW);
            }
            _ => return false,
        }
    }
}

fn within_limit(decoded_bytes: Option<usize>) -> Result<usize, BadImage> {
    decoded_bytes
        .filter(|&bytes| bytes <= MAX_DECODED_BYTES)
        .ok_or_else(|| bad(TOO_LARGE))
}

/// A pixel's colour: grey is all three channels, and alpha is dropped.
fn rgb<T: Copy, const N: usize>(pixel: [T; N]) -> [T; RGB] {
    if N < RGB {
        [pixel[0]; RGB]
    } else {
        [pixel[0], pixel[1], pixel[2]]
    }
}

/// One channel of one pixel, at the depth of its file.
trait Sample: Copy {
    fn value(self) -> f32;
    fn to_u8(self) -> u8;
    /// A filtered value, rounded to this depth and then to 8 bits.
    fn round_to_u8(value: f32) -> u8;
}

impl Sample for u8 {
    fn value(self) -> f32 {
        self.into()
    }

    fn to_u8(self) -> u8 {
        self
    }

    fn round_to_u8(value: f32) -> u8 {
        value.round() as u8
    }
}

/// 16 bits, big-endian.
impl Sample for [u8; 2] {
    fn value(self) -> f32 {
        u16::from_be_bytes(self).into()
    }

    /// `sample * 255 / 65535`, rounded to nearest.
    fn to_u8(self) -> u8 {
        ((u32::from(u16::from_be_bytes(self)) + 128) / 257) as u8
    }

    fn round_to_u8(value: f32) -> u8 {
        (value.round() as u16).to_be_bytes().to_u8()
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

/// Resample `N` interleaved channels from `(width, height)` to `(width, height)` as RGB8:
/// down each column, then along each row, rounding once at the end.
fn resize<S: Sample, F: Filter, const N: usize>(
    samples: &[S],
    from: (usize, usize),
    to: (usize, usize),
) -> Vec<u8> {
    let (pixels, _) = samples.as_chunks::<N>();
    let mut out = Vec::with_capacity(to.0 * to.1 * RGB);
    if from == to {
        for &pixel in pixels {
            out.extend(rgb(pixel).map(S::to_u8));
        }
        return out;
    }
    let columns = windows::<F>(from.0, to.0);
    let mut row = vec![[0.0f32; N]; from.0];
    for Window { first, weights } in windows::<F>(from.1, to.1) {
        row.fill([0.0; N]);
        for (source, weight) in pixels[first * from.0..].chunks_exact(from.0).zip(weights) {
            for (sums, pixel) in row.iter_mut().zip(source) {
                for c in 0..N {
                    sums[c] += pixel[c].value() * weight;
                }
            }
        }
        for Window { first, weights } in &columns {
            let mut sums = [0.0f32; N];
            for (pixel, weight) in row[*first..].iter().zip(weights) {
                for c in 0..N {
                    sums[c] += pixel[c] * weight;
                }
            }
            out.extend(rgb(sums).map(S::round_to_u8));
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
        // IEND is the last 12 bytes: the picture is whole without it.
        let picture = RGBA8_PNG.len() - 12;
        for end in 8..picture {
            let cut = DecodedImage::decode(&RGBA8_PNG[..end]);
            assert!(cut.is_err(), "cut at {end}");
        }
        for at in 8..picture {
            let mut flipped = RGBA8_PNG.to_vec();
            flipped[at] ^= 1;
            assert!(DecodedImage::decode(&flipped).is_err(), "flipped at {at}");
        }
    }

    /// 64x64 grey, every checksum right, with the data of 20 rows.
    #[test]
    fn a_png_short_of_rows_is_refused() {
        let short = include_bytes!("../tests/images/short.png");
        assert!(DecodedImage::decode(short).is_err());
    }

    #[test]
    fn a_canvas_past_the_limit_is_refused() {
        let bomb = include_bytes!("../tests/images/65536x65536.png");
        assert_eq!(DecodedImage::decode(bomb).err(), Some(bad(TOO_LARGE)));
    }
}
