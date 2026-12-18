// SPDX-License-Identifier: Apache-2.0
//! The int8 KV codec, oMLX's `affine8` (`omlx/affine4.py`, `Affine8Codec`): each head row of K and
//! V is rotated — a fixed ±1 sign per element, then an orthonormal Walsh–Hadamard transform — and
//! stored as signed 8-bit codes against one scale for the row:
//! `scale = max(max(r) / 127, −min(r) / 128)`, `code = round(r / scale)` in `−128..=127`.
//!
//! A row decodes, in the rotated domain, as `code · scale`; attention runs there — the query
//! rotated once, `q·k = rot(q)·rot(k)`, and the output, a sum of rotated values, rotated back
//! once. A layer's store holds a row per (KV slot, KV head), `slot · num_kv_heads + kv_head`: its
//! `head_dim` code bytes, and its scale as one `f32`. This module is the host reference a target's
//! kernels encode and decode against, and the rule deciding which models code their KV.

/// How a model's KV cache is stored. Fixed per model when it is built ([`codec_for`]; a target
/// that stores a float8 cache gives every model that holds KV [`KvCodec::Fp8E4m3`]); nothing
/// chooses between them at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvCodec {
    /// Uncompressed, in the model's own dtype.
    Dense,
    /// One int8 code per rotated element and one f32 scale per head row.
    Int8,
    /// One float8 e4m3 byte per element, saturated at the format's max — the reference's
    /// `kv_cache_dtype=fp8` — at the checkpoint's KV scales ([`KvCacheScales`]). Every KV writer
    /// quantizes its new K and V ahead of the store
    /// (`scratchy_subtile::kv_codec::expand_kv_quantize`).
    Fp8E4m3(KvCacheScales),
}

/// ⭐ A FLOAT8 KV CACHE'S SCALES — the reference's per-layer `(k_scale, v_scale)`
/// (spyre-inference `spyre_attn.py:1993-2002`), as the model's config states them at build.
/// `Unscaled`: the config states no `kv_cache_scheme`, so K and V are stored as they are —
/// `quantize_kv` divides by nothing, the attention's softmax scale takes no `k_scale` and its
/// output no `v_scale`. A stated scheme adds its variant with its per-layer values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvCacheScales {
    Unscaled,
}

impl KvCodec {
    pub const fn is_int8(self) -> bool {
        matches!(self, Self::Int8)
    }
}

impl std::fmt::Display for KvCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dense => f.write_str("dense"),
            Self::Int8 => f.write_str("int8"),
            Self::Fp8E4m3(_) => f.write_str("fp8 e4m3"),
        }
    }
}

mod numbers;
pub use numbers::{MAX_CODE, MIN_CODE};
use numbers::{SIGN_LAST_SHIFT, SIGN_ROUNDS, SIGN_SEED};

/// The head dims a target's kernels code: the powers of two from `min` to `max`, its table's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodedHeads {
    min: u32,
    max: u32,
}

impl CodedHeads {
    /// A target's table: the narrowest and the widest head its kernels code.
    pub const fn new(min: u32, max: u32) -> Self {
        Self { min, max }
    }

    pub const fn min(self) -> u32 {
        self.min
    }

    pub const fn max(self) -> u32 {
        self.max
    }

    /// Whether a head of `head_dim` is coded: the one law.
    pub const fn admits(self, head_dim: u32) -> bool {
        head_dim.is_power_of_two() && head_dim >= self.min && head_dim <= self.max
    }
}

/// ⭐ THE HEAD DIMS A TARGET'S FLOAT8 STORE HOLDS — every head whole sticks of its float8 format,
/// `elems_per_stick` elements a stick (spyre-inference's `head_size % 128`: "a float8 stick holds
/// 128 elements"). The target states its stick ([`HeadTable`]); the law is this type's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8Heads {
    elems_per_stick: std::num::NonZeroU32,
}

impl Fp8Heads {
    /// A target's float8 stick, in elements.
    pub const fn new(elems_per_stick: std::num::NonZeroU32) -> Self {
        Self { elems_per_stick }
    }

    pub const fn elems_per_stick(self) -> u32 {
        self.elems_per_stick.get()
    }

    /// Whether a head of `head_dim` is stored: whole sticks, the one law.
    pub const fn admits(self, head_dim: u32) -> bool {
        head_dim.is_multiple_of(self.elems_per_stick.get())
    }
}

/// ⭐ A TARGET'S TABLE OF THE HEADS ONE CODEC STORES — what [`codec_for`] reads, one table a codec:
/// int8 codes ([`CodedHeads`]), float8 bytes ([`Fp8Heads`]).
pub trait HeadTable: Copy {
    /// Whether a head of `head_dim` is stored: the table's one law.
    fn admits(self, head_dim: u32) -> bool;
    /// Why a model with a head of `head_dim` the table does not store keeps a dense cache.
    fn refuses(self, head_dim: u32) -> DenseReason;
}

impl HeadTable for CodedHeads {
    fn admits(self, head_dim: u32) -> bool {
        CodedHeads::admits(self, head_dim)
    }

    fn refuses(self, head_dim: u32) -> DenseReason {
        DenseReason::HeadDim {
            head_dim,
            coded: self,
        }
    }
}

impl HeadTable for Fp8Heads {
    fn admits(self, head_dim: u32) -> bool {
        Fp8Heads::admits(self, head_dim)
    }

    fn refuses(self, head_dim: u32) -> DenseReason {
        DenseReason::Fp8HeadDim {
            head_dim,
            heads: self,
        }
    }
}

/// Element `e`'s sign before the transform: a fixed ±1 the sign hash of `e` decides.
pub const fn sign(e: u32) -> f32 {
    let mut z = (e as u64).wrapping_add(SIGN_SEED);
    let mut r = 0;
    while r < SIGN_ROUNDS.len() {
        let (shift, mul) = SIGN_ROUNDS[r];
        z = (z ^ (z >> shift)).wrapping_mul(mul);
        r += 1;
    }
    z ^= z >> SIGN_LAST_SHIFT;
    match z & 1 {
        0 => 1.0,
        _ => -1.0,
    }
}

/// What a model's KV cache holds a row of: what its codec is decided from.
#[derive(Clone, Copy, Debug)]
pub enum KvRows {
    /// No KV cache (an encoder, a vision tower).
    None,
    /// Key rows whose leading lanes are the values (`Values::KeyLeading`): no V of their own.
    KeyRowValues,
    /// Per-head K and V: the base class's head width, and the full-context layers' (the same on
    /// a uniform model).
    Heads { head_dim: u32, global_head_dim: u32 },
}

/// Why a model keeps a dense KV cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseReason {
    NoKvCache,
    /// The codec rotates a key row as one vector, and the values are its leading lanes.
    KeyRowValues,
    /// A head the target's kernels do not code ([`CodedHeads`]).
    HeadDim {
        head_dim: u32,
        coded: CodedHeads,
    },
    /// A head not whole sticks of the target's float8 format ([`Fp8Heads`]).
    Fp8HeadDim {
        head_dim: u32,
        heads: Fp8Heads,
    },
    /// The config states a `kv_cache_scheme`: per-layer KV scales whose values live only in the
    /// checkpoint's tensors, which no build-time path reads.
    StatedKvScales,
}

impl std::fmt::Display for DenseReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoKvCache => f.write_str("it has no KV cache"),
            Self::KeyRowValues => {
                f.write_str("its values are its key rows' leading lanes, which the codec rotates")
            }
            Self::HeadDim { head_dim, coded } => write!(
                f,
                "head_dim {head_dim} is not a power of two from {} to {}",
                coded.min(),
                coded.max()
            ),
            Self::Fp8HeadDim { head_dim, heads } => write!(
                f,
                "head_dim {head_dim} is not whole float8 sticks of {}",
                heads.elems_per_stick()
            ),
            Self::StatedKvScales => f.write_str(
                "its config states a kv_cache_scheme, whose per-layer scales only the \
                 checkpoint's tensors hold",
            ),
        }
    }
}

/// The codec whose heads `table` states, for a model whose KV cache holds `rows`, or why it stays
/// dense. The one rule: the lowering injects the codec, the factory provisions it and the worker
/// sizes its pool from the `KV_CODEC` this decides.
pub fn codec_for(rows: KvRows, table: impl HeadTable) -> Result<(), DenseReason> {
    let (head_dim, global_head_dim) = match rows {
        KvRows::None => return Err(DenseReason::NoKvCache),
        KvRows::KeyRowValues => return Err(DenseReason::KeyRowValues),
        KvRows::Heads {
            head_dim,
            global_head_dim,
        } => (head_dim, global_head_dim),
    };
    match [head_dim, global_head_dim]
        .into_iter()
        .find(|&hd| !table.admits(hd))
    {
        Some(head_dim) => Err(table.refuses(head_dim)),
        None => Ok(()),
    }
}

/// The orthonormal Walsh–Hadamard transform of `x` in place (its own inverse).
fn hadamard(x: &mut [f32]) {
    let n = x.len();
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (x[j], x[j + h]);
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h *= 2;
    }
    let norm = (n as f32).sqrt().recip();
    x.iter_mut().for_each(|v| *v *= norm);
}

/// `x` rotated: signed, then transformed.
pub fn rotate(x: &[f32]) -> Vec<f32> {
    let mut r: Vec<f32> = (0u32..).zip(x).map(|(e, &v)| sign(e) * v).collect();
    hadamard(&mut r);
    r
}

/// `r` rotated back: transformed, then unsigned.
pub fn unrotate(r: &[f32]) -> Vec<f32> {
    let mut x = r.to_vec();
    hadamard(&mut x);
    (0u32..).zip(x).map(|(e, v)| sign(e) * v).collect()
}

/// A row coded: its codes and its scale.
pub fn encode_row(x: &[f32]) -> (Vec<i8>, f32) {
    let r = rotate(x);
    let hi = r.iter().copied().fold(0.0f32, f32::max);
    let lo = r.iter().copied().fold(0.0f32, f32::min);
    let scale = (hi / MAX_CODE).max(lo / MIN_CODE);
    let codes = r
        .iter()
        .map(|&v| match scale > 0.0 {
            true => (v / scale).round_ties_even().clamp(MIN_CODE, MAX_CODE) as i8,
            false => 0,
        })
        .collect();
    (codes, scale)
}

/// A row decoded in the rotated domain: `code · scale`.
pub fn decode_rotated(codes: &[i8], scale: f32) -> Vec<f32> {
    codes.iter().map(|&c| f32::from(c) * scale).collect()
}

/// A row decoded and rotated back.
pub fn decode_row(codes: &[i8], scale: f32) -> Vec<f32> {
    unrotate(&decode_rotated(codes, scale))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rotation is orthonormal: it keeps a row's dot products, and undoes itself.
    #[test]
    fn the_rotation_keeps_dot_products() {
        let x: Vec<f32> = (0..128)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
            .collect();
        let y: Vec<f32> = (0..128)
            .map(|i| ((i * 11 % 53) as f32 - 26.0) / 5.0)
            .collect();
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f32>();
        assert!((dot(&x, &y) - dot(&rotate(&x), &rotate(&y))).abs() < 1e-2);
        for (a, b) in x.iter().zip(unrotate(&rotate(&x))) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    /// A row round-trips within half a code step a rotated element.
    #[test]
    fn a_row_round_trips() {
        for dim in [64usize, 128, 256, 512] {
            let x: Vec<f32> = (0..dim)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
                .collect();
            let (codes, scale) = encode_row(&x);
            let back = decode_row(&codes, scale);
            let err = x
                .iter()
                .zip(&back)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                .sqrt();
            assert!(
                err <= 0.5 * scale * (dim as f32).sqrt(),
                "dim {dim}: error {err}, scale {scale}"
            );
        }
    }

    /// The codec takes a power-of-two head no wider than its kernels hold, and per-head K and V.
    #[test]
    fn the_codec_takes_power_of_two_heads() {
        let coded = CodedHeads::new(64, 512);
        let g = |head_dim| KvRows::Heads {
            head_dim,
            global_head_dim: head_dim,
        };
        let dense = |head_dim| Err(DenseReason::HeadDim { head_dim, coded });
        assert_eq!(codec_for(g(128), coded), Ok(()));
        assert_eq!(codec_for(g(512), coded), Ok(()));
        assert_eq!(codec_for(g(96), coded), dense(96));
        assert_eq!(codec_for(g(32), coded), dense(32));
        assert_eq!(codec_for(g(1024), coded), dense(1024));
        assert_eq!(
            codec_for(KvRows::KeyRowValues, coded),
            Err(DenseReason::KeyRowValues)
        );
        assert_eq!(codec_for(KvRows::None, coded), Err(DenseReason::NoKvCache));
    }

    /// A float8 store takes a head whole sticks of its format, and per-head K and V.
    #[test]
    fn the_float8_store_takes_whole_stick_heads() {
        let heads = Fp8Heads::new(std::num::NonZeroU32::new(128).expect("a stick holds elements"));
        let g = |head_dim| KvRows::Heads {
            head_dim,
            global_head_dim: head_dim,
        };
        let dense = |head_dim| Err(DenseReason::Fp8HeadDim { head_dim, heads });
        assert_eq!(codec_for(g(128), heads), Ok(()));
        assert_eq!(codec_for(g(256), heads), Ok(()));
        assert_eq!(codec_for(g(64), heads), dense(64));
        assert_eq!(codec_for(g(96), heads), dense(96));
        assert_eq!(
            codec_for(
                KvRows::Heads {
                    head_dim: 256,
                    global_head_dim: 64
                },
                heads
            ),
            dense(64)
        );
        assert_eq!(
            codec_for(KvRows::KeyRowValues, heads),
            Err(DenseReason::KeyRowValues)
        );
        assert_eq!(codec_for(KvRows::None, heads), Err(DenseReason::NoKvCache));
    }
}
