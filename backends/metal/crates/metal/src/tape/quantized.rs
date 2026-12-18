// Copyright © 2024 Apple Inc.
// SPDX-License-Identifier: Apache-2.0

//! MLX-affine int4 dequantization dispatcher.
//!
//! Wraps the `affine_dequantize_*_gs_*_b_4` kernels in
//! `shaders/quantized_dequantize.metal` (faithful port of
//! `mlx/backend/metal/kernels/quantized.h:2536`).
//!
//! Mirrors `mlx/backend/metal/quantized.cpp:1657
//! fast::Quantize::eval_gpu`'s dequantize path:
//!
//! ```text
//!   constexpr int simd_size = 32;                       // unused for dequant
//!   int packs_per_int = 8 / bits;                       // 2 for bits=4
//!   size_t nthreads = out.size() / packs_per_int;       // = n_bytes
//!   auto grid_shape = w.shape();
//!   grid_shape.back() *= uint8_per_uint32;              // u32 → bytes
//!   compute_encoder.dispatch_threads(grid_dims, group_dims);
//! ```
//!
//! Bits = 4 only; other bits land alongside the qmv/qmm kernels.

/// Activation / output dtype the affine quant kernels read and write —
/// the kernel template parameter `T_act`.
/// Picks between the `affine_*_f16_s_*_*` and `affine_*_bf16_s_*_*`
/// symbol families. Historical name retained: this was `DequantDtype`
/// pre-P10b, when the `<T>` template covered both activation and scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DequantDtype {
    F16,
    Bf16,
}

impl DequantDtype {
    pub fn symbol_infix(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
        }
    }

    pub fn elem_size(self) -> usize {
        2
    }
}

/// `ScaleDtype` relocated to the cfg-free `scratchy-tensors` core so
/// the `scratchy-ir` `CanonicalParams::SCALE_DTYPE` const can name
/// it. Re-exported here so the metal quant kernels (+ the
/// `interpreter::metal::mod` re-export) keep resolving via this path.
pub use scratchy_tensors::ScaleDtype;

use crate::tape::ids::{Int4Bits, PackedBits, PackedGroupSize};

// ─────────────────────────────────────────────────────────────────
// Decode-bucket qmv dispatcher — port of `quantized.cpp:1365
// dispatch_qmv` + `:177 qmv_quad` + `:235 qmv` (which itself picks
// qmv_fast vs qmv).
// ─────────────────────────────────────────────────────────────────

/// Picked qmv variant for a given `(M, N, K, bits)` shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QmvKernel {
    /// `affine_qmv_quad_*_d_<d>_*` — K must equal 64 or 128, bits must
    /// be a power of two. Most efficient on tiny K (e.g. head_dim
    /// projections). MLX `qmv_quad`.
    Quad { d: u32 },
    /// `affine_qmv_fast_*` — [`qmv_fast_covers`]: whole 8-row tiles, a row of whole lane
    /// chunks. The decode hot path for Llama / Qwen / Gemma. MLX `qmv_fast`, which takes only
    /// whole 512-value blocks; ours finishes the row's last partial block too.
    Fast,
    /// `affine_qmv_fast_*_t8_*` — [`QmvKernel::Fast`] at MLX's 8-row threadgroups
    /// ([`QMV_FAST_FOLD_TILE_ROWS`]), the pick for the m≥2 buckets a pre-gen-15 GPU
    /// decodes with: the small-M wide band that would take them needs gen-15+
    /// ([`affine_qmv_wide_ok`](crate::targets::affine_qmv_wide_ok): M3+). The fold
    /// streams each matrix's weights once per row at either tile, and
    /// there the 4-row tile only doubles the threadgroup count — #312 cost a third of
    /// granite c4 decode TPOT on an M1 Max this way — so it keeps MLX's tile. One-row
    /// buckets keep [`QmvKernel::Fast`]: #312's measured single-stream win.
    FastFold,
    /// `affine_qmv_*` — generic fallback with bounds-checked tail.
    Generic,
    /// `affine_qmv_tiny_*` — sub-tile N (`N < 8`) at one row, power-of-two
    /// bits: the generic kernel's guarded path leaves a whole simdgroup
    /// idle (its lanes map to output rows that don't exist) and walks K in
    /// `values_per_thread × 32`-value blocks — 16 serial blocks at b8's
    /// packing, K = 2048. Ours splits K across BOTH simdgroups of one
    /// threadgroup (64 lanes), combines the partials through threadgroup
    /// memory. MLX dispatches its `qmv` here; the divergence is the same
    /// class as #326 — measured faster, same math.
    Tiny,
    /// `affine_qmv_wide_*_nv_<nv>_kl_8` — the small-M band (`2 ≤ M <
    /// vector_limit`): each weight group is dequantized once and
    /// reused across `nv` input vectors, so weight traffic is
    /// M-independent where the plain qmv re-streams the whole matrix
    /// per row. MLX `qmv_wide` (gen-15+ for affine). `nv` is the
    /// per-threadgroup vector tile, `ceil(M / ceil(M/5))` capped at 5
    /// (`quantized.cpp:555`).
    Wide { nv: u32 },
}

impl QmvKernel {
    /// The times the kernel streams a matrix's weights over `rows` rows: the wide band once a
    /// vector tile, every other kernel once a row.
    pub fn weight_streams(self, rows: u32) -> u32 {
        match self {
            Self::Wide { nv } => rows.div_ceil(nv),
            Self::Quad { .. } | Self::Fast | Self::FastFold | Self::Generic | Self::Tiny => rows,
        }
    }
}

/// Pick the right qmv variant per MLX `quantized.cpp:1826 dispatch_qmv`:
/// quad first (tiny K), then the small-M wide band (`M ≥ 2` on gen-15+ —
/// M3 and later, [`affine_qmv_wide_ok`](crate::targets::affine_qmv_wide_ok)),
/// then fast/generic.
///
/// ```text
/// if ((K == 128 || K == 64) && is_power_of_2(bits)) → qmv_quad(d=K)
/// else if (M >= 2 && gen >= 15)                     → qmv_wide(nv)
/// else                                              → qmv(...)
///   bool fast = N % bn == 0 && K % 512 == 0;  // bn = 8
/// ```
///
/// Our one departure from MLX's `dispatch_qmv`: without the wide band (a pre-gen-15
/// target), the m≥2 buckets the band would have taken decode on the fast kernel's
/// fold twin (`FastFold`) instead — MLX's 8-row threadgroups, not the one-row
/// kernel's 4 ([`QMV_FAST_TILE_ROWS`]).
pub fn pick_qmv_kernel_wide(n: u32, k: u32, bits: u32, m: u32, wide_ok: bool) -> QmvKernel {
    let pow2_bits = bits != 0 && (bits & (bits - 1)) == 0;
    if (k == 64 || k == 128) && pow2_bits {
        QmvKernel::Quad { d: k }
    } else if m >= 2 && wide_ok {
        // vecs_per_tg = ceil(M / ceil(M/5)) capped at 5 (quantized.cpp:555).
        let n_tiles = m.div_ceil(5);
        QmvKernel::Wide {
            nv: m.div_ceil(n_tiles),
        }
    } else if m == 1 && n < 8 && matches!(bits, 2 | 4 | 8) && k.is_multiple_of(16) {
        // Sub-tile N at one row: the generic kernel's guarded path parks a
        // whole simdgroup and serializes K — the tiny kernel puts both to
        // work. Power-of-two bits only: the 3/5/6-bit packings' word
        // indexing doesn't divide by lane; K a whole multiple of the
        // 16-value lane chunk, so no bounds-checked tail is needed.
        QmvKernel::Tiny
    } else if qmv_fast_covers(n, k) {
        if m >= 2 {
            QmvKernel::FastFold
        } else {
            QmvKernel::Fast
        }
    } else {
        QmvKernel::Generic
    }
}

/// The values one lane of `qmv_fast_impl` loads a block, at its widest over the bit widths it
/// serves (`quantized_qmv.metal`: 16 at 2-5 bits, 8 at 6 and 8).
pub const QMV_FAST_K_STEP: u32 = 16;

/// Whether `qmv_fast_impl` computes an `n × k` matvec: whole 8-row tiles, and a row whose part
/// past its whole 512-value blocks is whole lane chunks. Gemma's 2816, 2112 and 704 are; MLX's
/// `qmv_fast` takes only multiples of 512 and leaves them to the half-width `qmv`.
pub const fn qmv_fast_covers(n: u32, k: u32) -> bool {
    n.is_multiple_of(8) && k.is_multiple_of(QMV_FAST_K_STEP)
}

/// The most output columns a projection runs the row-parallel fast matvec ([`QmvKernel::Fast`]) at
/// for, at a bucket of up to [`NARROW_MATVEC_ROWS`] rows on a NAX device ([`narrow_matvec`]).
///
/// Its grid is a threadgroup a (row, 4 columns), where the wide matvec's is one a (5 rows, 8
/// columns) and the NAX GEMM's one a 64 x 64 tile: a narrow projection's few columns give those
/// a handful of threadgroups (the NAX GEMM ONE) and leave the cores idle, while its weights are
/// small enough that the fast matvec's re-read of them a row comes from cache. M5 Max, µs a
/// dispatch, DRAM-cold (`narrow_projection_at_verify_buckets`), NAX / wide / fast at 2-32 and at
/// 64 rows: Qwen3.8-27B's GDN `a`, `b` (48 x 5120) 112 / 12-16 / 7.0-7.7 and 102 / 18 / 13.5;
/// Qwen3.6-35B-A3B's (32 x 2048) 44 / 6.7-8.4 / 4.9-5.2 and 40 / 10 / 7.7. On a quarter of its
/// cores (four copies between the same barriers: a 10-core base M5 emulated by width) the fast
/// matvec stays within ~1.3x of the wide one through 64 columns and 3x ahead of the NAX GEMM
/// (64 x 5120 at 64 rows: 44 / 32 / 97 fast / wide / NAX); at 128 columns it is 1.5x behind the
/// wide one (87 / 58 at 64 rows).
pub const NARROW_MATVEC_COLS: u32 = 64;

/// The most rows a bucket runs a narrow projection's fast matvec at ([`narrow_matvec`]): the
/// first prefill-shaped bucket, which a model without 16- and 32-row buckets plays its 2-4-lane
/// verify on (Qwen3.8-27B's default ladder: 8 then 64). Its re-read of the weights a row grows
/// with the rows, and at the 512-row bucket the NAX GEMM's tiles win (48 x 5120, µs a dispatch,
/// a quarter of the cores: NAX 124, fast 250; at 128 rows NAX 104, fast 66).
pub const NARROW_MATVEC_ROWS: u32 = 64;

/// Whether an `n × k` `bits`-bit projection at an `m`-row bucket on a NAX device runs the
/// row-parallel fast matvec, whatever the bucket's matvec / matmul boundary
/// ([`get_qmv_batch_limit`]): 4-bit (the width measured), at most [`NARROW_MATVEC_COLS`] columns
/// the one-row bucket's matvec is the fast one for (not the quad's K band), at 2 to
/// [`NARROW_MATVEC_ROWS`] rows. Each row's sum is the one-row matvec's: a threadgroup row a row,
/// its rows apart.
pub fn narrow_matvec(n: u32, k: u32, bits: u32, m: u32) -> bool {
    (2..=NARROW_MATVEC_ROWS).contains(&m)
        && n <= NARROW_MATVEC_COLS
        && bits == 4
        && pick_qmv_kernel(n, k, bits) == QmvKernel::Fast
}

/// The M=1 form — `pick_qmv_kernel_wide` with `m = 1, wide_ok = false`.
pub fn pick_qmv_kernel(n: u32, k: u32, bits: u32) -> QmvKernel {
    pick_qmv_kernel_wide(n, k, bits, 1, false)
}

/// The rows an `affine_qmv_fast` threadgroup takes: its 2 simdgroups × the shader's
/// `QMV_FAST_ROWS` (2; MLX's tile is 8).
pub const QMV_FAST_TILE_ROWS: u32 = 4;

/// The rows an `affine_qmv_fast_t8` — the fold twin — threadgroup takes: its 2 simdgroups ×
/// MLX's 4 rows a simdgroup. [`QmvKernel::FastFold`].
pub const QMV_FAST_FOLD_TILE_ROWS: u32 = 8;

/// The rows a dense `affine_qmv_gated` threadgroup takes: `qmv_fast_impl`'s own sub-tile at
/// [`QMV_FAST_TILE_ROWS`] — half `qmv_impl`'s fixed 8, so a small gate/up pair (a MoE layer's
/// shared expert is ~1 MB) gets twice the threadgroups it needs to stream.
pub const fn gated_tile_rows(fast: bool) -> u32 {
    if fast { QMV_FAST_TILE_ROWS } else { 8 }
}

/// Threadgroup grid + threads-per-group for a picked qmv variant.
///
/// `qmv_quad`: `bn = quads_per_simd * results_per_quadgroup = 8 * 8 = 64`
/// (`quantized.cpp:193-198`); group is one simdgroup
/// (`(simdgroup_size=32, 1, 1)`).
///
/// `qmv`: `bn = 8`, `bk = 32`, group `(bk=32, 2, 1)` — 2 simdgroups (`quantized.cpp:251-254`);
/// `qmv_fast` the same group over [`QMV_FAST_TILE_ROWS`].
pub fn qmv_dispatch_shape(
    kernel: QmvKernel,
    m: u32,
    n: u32,
    b: u32,
) -> ((u32, u32, u32), (u32, u32, u32)) {
    match kernel {
        QmvKernel::Quad { .. } => {
            let bn: u32 = 64;
            ((m, n.div_ceil(bn), b), (32, 1, 1))
        }
        QmvKernel::Fast => ((m, n.div_ceil(QMV_FAST_TILE_ROWS), b), (32, 2, 1)),
        QmvKernel::FastFold => ((m, n.div_ceil(QMV_FAST_FOLD_TILE_ROWS), b), (32, 2, 1)),
        QmvKernel::Generic => ((m, n.div_ceil(8), b), (32, 2, 1)),
        QmvKernel::Tiny => {
            // One threadgroup per (row, batch): all of N lives in it, both
            // simdgroups splitting K (the reduce crosses them through
            // threadgroup memory).
            ((m, 1, b), (32, 2, 1))
        }
        QmvKernel::Wide { nv } => {
            // quantized.cpp:559-571: rows_per_tg = (32 / k_lanes=8) × 2
            // simdgroups = 8; group (32, 2, 1); grid
            // (ceil(M / nv), ceil(N / 8), B). The M axis does NOT take
            // an m_scaling — nv is baked per bucket so the grid is exact.
            let _ = nv;
            let rows_per_tg: u32 = 8;
            ((m.div_ceil(nv), n.div_ceil(rows_per_tg), b), (32, 2, 1))
        }
    }
}

/// Format the kernel symbol name for a picked qmv variant. Matches the
/// `INST_QMV_*` macros in `shaders/quantized_qmv.metal`.
pub fn qmv_kernel_name(
    kernel: QmvKernel,
    dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    group_size: u32,
    bits: u32,
    batched: bool,
) -> String {
    let dtype = dtype.symbol_infix();
    let sdt = scale_dtype.symbol_infix();
    let batch = if batched { 1 } else { 0 };
    match kernel {
        QmvKernel::Quad { d } => {
            format!("affine_qmv_quad_{dtype}_s_{sdt}_gs_{group_size}_b_{bits}_d_{d}_batch_{batch}",)
        }
        QmvKernel::Fast => {
            format!("affine_qmv_fast_{dtype}_s_{sdt}_gs_{group_size}_b_{bits}_batch_{batch}",)
        }
        QmvKernel::FastFold => {
            assert!(
                !batched,
                "FastFold is the fold (m≥2) decode matvec — never batched"
            );
            format!("affine_qmv_fast_{dtype}_s_{sdt}_gs_{group_size}_b_{bits}_t8_batch_0")
        }
        QmvKernel::Generic => {
            format!("affine_qmv_{dtype}_s_{sdt}_gs_{group_size}_b_{bits}_batch_{batch}",)
        }
        QmvKernel::Tiny => {
            format!("affine_qmv_tiny_{dtype}_s_{sdt}_gs_{group_size}_b_{bits}_batch_{batch}",)
        }
        QmvKernel::Wide { nv } => {
            format!(
                "affine_qmv_wide_{dtype}_s_{sdt}_gs_{group_size}_b_{bits}_nv_{nv}_kl_8_batch_{batch}",
            )
        }
    }
}

/// `&'static str` view of [`qmv_kernel_name`] for the lowering pass.
/// `LoweredCommand::function` is `&'static str`, so the macro-emit
/// path can't allocate a `String` here. Covers the non-batched (B=1)
/// instantiations only (`batch_0`); MoE batched=1 lands with P13.
///
/// Composes the `affine_qmv_{quad,fast,generic}_<dtype>_s_<scale>_gs_<gs>_b_4[_d_<D>]_batch_0`
/// symbol from the kernel-variant axes. Returns `&'static str` via a
/// process-lifetime `LazyLock` cache so the same `(kernel, dtype,
/// scale, gs)` key always returns the same pointer (the worker's
/// `SpecializedPipelineCache` uses it as a HashMap key). The cache is
/// the seam where `(F16 × BF16 scale-dtype × {32,64,128} group-size ×
/// 3-kernel-variant)` instantiations get materialized as leaked
/// `&'static str` — no per-call format! and no 144-arm match table.
pub fn qmv_kernel_static_name(
    kernel: QmvKernel,
    dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    bits: PackedBits,
    group_size: PackedGroupSize,
) -> &'static str {
    let (bits, group_size) = (bits.get(), group_size.get());
    let key = (kernel, dtype, scale_dtype, group_size, bits);
    use std::collections::HashMap;
    use std::sync::OnceLock;
    type NameKey = (QmvKernel, DequantDtype, ScaleDtype, u32, u32);
    type NameCache = std::sync::Mutex<HashMap<NameKey, &'static str>>;
    static CACHE: OnceLock<NameCache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    let mut guard = cache.lock().expect("qmv_kernel_static_name cache poisoned");
    if let Some(&v) = guard.get(&key) {
        return v;
    }
    let dtype_s = dtype.symbol_infix();
    let scale_s = scale_dtype.symbol_infix();
    let owned = match kernel {
        QmvKernel::Quad { d } => {
            if !matches!(d, 64 | 128) {
                panic!(
                    "qmv_kernel_static_name: QmvKernel::Quad with unsupported D={d} \
                     — only 64 and 128 instantiated"
                );
            }
            format!("affine_qmv_quad_{dtype_s}_s_{scale_s}_gs_{group_size}_b_{bits}_d_{d}_batch_0")
        }
        QmvKernel::Fast => {
            format!("affine_qmv_fast_{dtype_s}_s_{scale_s}_gs_{group_size}_b_{bits}_batch_0")
        }
        QmvKernel::FastFold => {
            format!("affine_qmv_fast_{dtype_s}_s_{scale_s}_gs_{group_size}_b_{bits}_t8_batch_0")
        }
        QmvKernel::Generic => {
            format!("affine_qmv_{dtype_s}_s_{scale_s}_gs_{group_size}_b_{bits}_batch_0")
        }
        QmvKernel::Tiny => {
            format!("affine_qmv_tiny_{dtype_s}_s_{scale_s}_gs_{group_size}_b_{bits}_batch_0")
        }
        QmvKernel::Wide { nv } => {
            if !matches!(nv, 2..=5) {
                panic!(
                    "qmv_kernel_static_name: QmvKernel::Wide with unsupported nv={nv} \
                     — only 2..=5 instantiated"
                );
            }
            format!(
                "affine_qmv_wide_{dtype_s}_s_{scale_s}_gs_{group_size}_b_{bits}_nv_{nv}_kl_8_batch_0"
            )
        }
    };
    let leaked: &'static str = Box::leak(owned.into_boxed_str());
    guard.insert(key, leaked);
    leaked
}

/// A qmv kernel as what picks it: `kernel` reading `dtype` activations and MLX-affine weights of
/// `bits`-bit codes, a `scale`-typed scale and bias a `group` columns — its symbol
/// [`qmv_kernel_static_name`]. Every value names one of the matvecs a vocabulary suffix holds
/// (`kernel_bindings::SuffixQmv`), whose symbols it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QmvSymbol {
    pub kernel: QmvKernel,
    pub dtype: DequantDtype,
    pub scale: ScaleDtype,
    pub bits: PackedBits,
    pub group: PackedGroupSize,
}

impl crate::off_tape::Symbol for QmvSymbol {
    fn name(self) -> &'static str {
        qmv_kernel_static_name(self.kernel, self.dtype, self.scale, self.bits, self.group)
    }

    fn path(self) -> String {
        let q = "::scratchy_target_metal::tape::quantized";
        let kernel = match self.kernel {
            QmvKernel::Quad { d } => format!("Quad {{ d: {d} }}"),
            QmvKernel::Fast => "Fast".to_owned(),
            QmvKernel::FastFold => "FastFold".to_owned(),
            QmvKernel::Generic => "Generic".to_owned(),
            QmvKernel::Tiny => "Tiny".to_owned(),
            QmvKernel::Wide { nv } => format!("Wide {{ nv: {nv} }}"),
        };
        let dtype = match self.dtype {
            DequantDtype::F16 => "F16",
            DequantDtype::Bf16 => "Bf16",
        };
        let scale = match self.scale {
            ScaleDtype::F16 => "F16",
            ScaleDtype::Bf16 => "Bf16",
        };
        let (bits, group) = (self.bits.get(), self.group.get());
        format!(
            "{q}::QmvSymbol {{ kernel: {q}::QmvKernel::{kernel}, dtype: {q}::DequantDtype::{dtype}, \
             scale: {q}::ScaleDtype::{scale}, \
             bits: ::scratchy_target_metal::tape::ids::PackedBits::of({bits}), \
             group: ::scratchy_target_metal::tape::ids::PackedGroupSize::of({group}) }}"
        )
    }
}

// ─────────────────────────────────────────────────────────────────
// `get_qmv_batch_limit` — port of `quantized.cpp:84`. Decides where
// the matvec / matmul boundary sits per arch generation. Used by
// `lower_one` to choose between `Instruction::PackedQmm` (matvec
// branch) and `Instruction::Gemm`-equivalent (matmul branch).
// ─────────────────────────────────────────────────────────────────

/// The smallest `vector_limit` [`get_qmv_batch_limit`] returns over every `(K, N, arch_gen)` — the
/// matvec band's floor. Every bucket of at most this many minus one rows is in the matvec band for
/// every shape and every gen class, whatever it lowers: the shared fold pass may fold a matmul's
/// ends there ([`ModelFoldFacts::matvec_ends`]) and the bucket folding must not merge buckets
/// across the boundary (the Sorted/Grouped MoE groupings of a bigger bucket cannot take them).
pub const QMV_MATVEC_BAND_ROWS: u32 = 5;

/// Vector-vs-matrix limit for a given `(K, N, arch_gen)`. M < limit
/// routes to `qmv*`; M >= limit routes to `qmm*` (P4).
///
/// MLX models the `arch_size` ('d' for desktop variants like M3 Ultra
/// vs. anything else) — scratchy's `MetalTargetProfile` doesn't track
/// that today, so we conservatively use the non-'d' branch (smaller
/// limits, more aggressive matvec routing). This matches MacBook Pro
/// M3/M4 Pro/Max behavior; M3/M4 Ultra would over-route to matvec
/// versus MLX, which is correct (qmv kernels handle small M fine —
/// just slightly less efficient than qmm at the high-M boundary).
pub fn get_qmv_batch_limit(k: u32, n: u32, arch_gen: crate::tape::targets::AppleSiliconGen) -> u32 {
    use crate::tape::targets::AppleSiliconGen as G;
    match arch_gen {
        G::M1 | G::M2 => {
            if k <= 2048 && n <= 2048 {
                14
            } else if k <= 4096 && n <= 4096 {
                10
            } else {
                6
            }
        }
        G::M3 | G::M4 | G::M5 => {
            if k <= 2048 && n <= 2048 {
                18
            } else if k <= 4096 && n <= 4096 {
                12
            } else {
                10
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────
// Prefill-bucket qmm_t dispatcher — port of `quantized.cpp:680 qmm()`
// (transpose=true branch) + `:774 qmm_splitk()`. Used when M >=
// vector_limit (matmul branch in `dispatch_qmv`'s outer
// `QuantizedMatmul::eval_gpu` rule).
// ─────────────────────────────────────────────────────────────────

/// How a NAX qmm_t threadgroup dequantizes its W tiles (`qmm_t_nax_impl`'s `producer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NaxDequant {
    /// MLX's `QuantizedBlockLoader`: every simdgroup fills its share of the one W tile
    /// between two barriers per K step, 128 threads and one 64 × 72 tile per threadgroup.
    Loader,
    /// A fifth simdgroup dequantizes the next K step's W tile into a second one while
    /// the four multiply, so the dequant overlaps the matrix unit — at 160 threads and
    /// two tiles per threadgroup, which fits fewer threadgroups on a core.
    Producer,
}

impl NaxDequant {
    /// Both schedules (the golden tests run each).
    pub const ALL: [Self; 2] = [Self::Loader, Self::Producer];

    /// Output tiles (64 wide) from which `Producer` beats `Loader`. Narrower, the matmul
    /// is bound on streaming its activations, each block shared by few threadgroups,
    /// and the producer's fewer resident threadgroups cost more than its overlap saves.
    /// Base M5, both alternated in one process at 2048 / 8192 rows: ≤ 2 tiles +3..+10%;
    /// ≥ 6 tiles −1..−10%, the producer faster in every cell.
    pub const PRODUCER_MIN_N_TILES: u32 = 6;
    /// K steps (64 deep) from which the overlap pays for the first tile, which nothing
    /// overlaps: K = 1024 (16 steps) −0..−3% in every run; K = 704 (11 steps) swung
    /// between −3% and +1.2% across runs, so the loader keeps it.
    pub const PRODUCER_MIN_K_STEPS: u32 = 16;
    /// Rows of a bucket's smallest request from which the producer runs: more than two of its
    /// 64-row tiles. Base M5, µs loader / producer at 128, 512 and 1024 rows: gpt-oss q
    /// 4096 x 2880 289 / 245, 927 / 840, 1829 / 1646; GLM-4.7-Flash o 2048 x 5120
    /// 261 / 255, 903 / 805, 1747 / 1569. At 64 rows it loses on the narrow shapes (GLM
    /// q_a 768 x 2048 53 / 81), so a bucket a 65-row request runs in keeps the loader.
    pub const PRODUCER_MIN_ROWS: u32 = 2 * NAX_QMM_TILE + 1;
    /// Whether an `n`-column, `k`-deep matmul is wide and deep enough for the producer.
    const fn tiles(n: u32, k: u32) -> bool {
        n.div_ceil(64) >= Self::PRODUCER_MIN_N_TILES && k / 64 >= Self::PRODUCER_MIN_K_STEPS
    }

    /// The schedule for a `k`-deep, `n`-column matmul in a bucket whose smallest request has
    /// `fewest_rows`: `Producer` only where it is measured to beat MLX's loader, which runs
    /// everywhere else.
    pub const fn for_shape(fewest_rows: std::num::NonZeroU32, n: u32, k: u32) -> Self {
        Self::for_pairs(fewest_rows.get(), n, k)
    }

    /// The schedule for an expert GEMM in a bucket whose smallest request holds `fewest_pairs`
    /// token x expert rows: the rows cut of [`Self::for_shape`], each pair a row. A grouped
    /// GEMM pads every expert's run to whole tiles, so it is past the cut in tiles well before
    /// it is in pairs. Base M5, µs loader / producer over a routed layout:
    ///
    /// | gate shape (n x k), experts | 132-136 pairs | 260-264 | 512 | 1024 |
    /// |---|---|---|---|---|
    /// | 512 x 2048, 256 | 881 / 818 | 1376 / 1273 | 1797 / 1677 | 2031 / 1895 |
    /// | 704 x 2816, 128 | 1331 / 1261 | 1756 / 1658 | 2036 / 1932 | 2070 / 1958 |
    /// | 1536 x 2048, 64 | 1271 / 1199 | 1549 / 1450 | 1572 / 1468 | 1592 / 1462 |
    pub const fn for_pairs(fewest_pairs: u32, n: u32, k: u32) -> Self {
        if fewest_pairs >= Self::PRODUCER_MIN_ROWS && Self::tiles(n, k) {
            Self::Producer
        } else {
            Self::Loader
        }
    }

    /// Threads per threadgroup. `Loader` is MLX's 3D (32, wn=2, wm=2) — the kernel maps
    /// its 2×2 output sub-tile grid from `simdgroup_index_in_threadgroup` alone, and the
    /// MPP `matmul2d` scheduler runs the 3D shape ~7% faster than a flat (128, 1, 1).
    pub const fn threads(self) -> (u32, u32, u32) {
        match self {
            Self::Loader => (32, 2, 2),
            Self::Producer => (32, 5, 1),
        }
    }

    /// The symbol stem after `affine_` / `affine_gather_`: `qmm_t_nax` / `qmm_t_nax_producer`.
    pub const fn symbol_stem(self) -> &'static str {
        match self {
            Self::Loader => "qmm_t_nax",
            Self::Producer => "qmm_t_nax_producer",
        }
    }
}

/// Picked qmm_t variant for a given `(M, N, K, B)` shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QmmTKernel {
    /// `affine_qmm_t_*_alN_<bool>_batch_0` — standard prefill matmul,
    /// transpose=true. Always fires for `B > 1` or when split_k
    /// reduces to 1. MLX `qmm` at `quantized.cpp:680`.
    Standard,
    /// `affine_qmm_t_splitk_*_alN_<bool>` — split-K variant. Fires only
    /// when `B == 1` and a non-trivial split_k is feasible (the
    /// `qmm_splitk` heuristic at `quantized.cpp:788-805` targets
    /// ~512 threadgroups; falls back to `Standard` if split_k ≤ 1).
    ///
    /// Instantiated for int4 codes alone: it carries the [`Int4Bits`] it was picked for.
    SplitK {
        split_k: u32,
        k_partition_size: u32,
        bits: Int4Bits,
    },
    /// `affine_qmm_t_nax_*_alN_<bool>_batch_0` — NAX (Apple9 / M4+)
    /// MMA path using `MetalPerformancePrimitives matmul2d`. Only
    /// selected when `is_nax == true` AND `K % 64 == 0`.
    /// 64×64×64 tile, no split-K (MLX NAX path at `quantized.cpp:695`).
    Nax(NaxDequant),
}

/// The output rows and columns one threadgroup's tile of a matrix-unit `qmm` takes (`BM`, `BN` of
/// `quantized_qmm_nax.metal`).
pub const NAX_QMM_TILE: u32 = 64;

impl QmmTKernel {
    /// The output rows (and columns) one threadgroup's tile takes: the matrix unit's
    /// [`NAX_QMM_TILE`], the simdgroup kernels' 32.
    pub fn tile(self) -> u32 {
        match self {
            QmmTKernel::Nax(_) => NAX_QMM_TILE,
            QmmTKernel::Standard | QmmTKernel::SplitK { .. } => 32,
        }
    }
}

/// Compute the splitk plan per MLX `qmm_splitk` (`quantized.cpp:788-805`):
///   bm=bn=32, target ~512 active threadgroups → split_k = max(1, 512 / (n_tiles*m_tiles))
///   cap by K/group_size, ensure K % (split_k * group_size) == 0
///   if split_k <= 1: fall back to standard qmm_t
pub fn pick_qmm_t_split_k(m: u32, n: u32, k: u32, group_size: u32) -> u32 {
    const BM: u32 = 32;
    const BN: u32 = 32;
    let n_tiles = n.div_ceil(BN);
    let m_tiles = m.div_ceil(BM);
    let current_tgs = n_tiles * m_tiles;
    if current_tgs == 0 {
        return 1;
    }
    let mut split_k = (512u32 / current_tgs).max(1);
    let group_cap = k / group_size;
    if group_cap == 0 {
        return 1;
    }
    split_k = split_k.min(group_cap);
    while split_k > 1 && !k.is_multiple_of(split_k * group_size) {
        split_k -= 1;
    }
    split_k
}

/// Pick the right qmm_t variant per MLX's matmul-branch routing.
/// Mirrors `quantized.cpp:1411-1424` plus the NAX gate at `:695`:
///
/// ```text
/// if is_nax && M >= 32 && K % 64 == 0 && group_size != 32: qmm_t_nax (M5+)
/// else if transpose && B == 1:                      qmm_splitk
/// else if transpose:                                qmm (transpose=true)
/// ```
///
/// `is_nax` should be `crate::tape::targets::is_nax_capable(profile.generation)`.
///
/// gs=32 is excluded from NAX dispatch because the BK=64 NAX shader
/// violates `BCOLS <= group_size` for gs=32; MLX handles that with a
/// specialized QuantizedBlockLoader path (different scale-indexing
/// semantics) which we haven't ported. gs=32 quants fall through to
/// the Standard qmm_t kernel instead.
pub fn pick_qmm_t_kernel(
    m: u32,
    fewest_rows: std::num::NonZeroU32,
    n: u32,
    k: u32,
    b: u32,
    group: PackedGroupSize,
    bits: PackedBits,
    is_nax: bool,
) -> QmmTKernel {
    let group_size = group.get();
    if let QmmTBatchKernel::Nax(dequant) =
        pick_qmm_t_batch_kernel(m, fewest_rows, n, k, group, is_nax)
    {
        return QmmTKernel::Nax(dequant);
    }
    // Split-K is instantiated for int4 codes alone: any other width takes the standard kernel.
    if let (1, Some(bits)) = (b, bits.int4()) {
        let split_k = pick_qmm_t_split_k(m, n, k, group_size);
        if split_k > 1 {
            return QmmTKernel::SplitK {
                split_k,
                k_partition_size: k / split_k,
                bits,
            };
        }
    }
    QmmTKernel::Standard
}

/// A qmm_t over a batch of matmuls (grid z, one weight block each): a batch's matmuls fill the
/// grid split-K would, so there is none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QmmTBatchKernel {
    Standard,
    Nax(NaxDequant),
}

impl From<QmmTBatchKernel> for QmmTKernel {
    fn from(k: QmmTBatchKernel) -> Self {
        match k {
            QmmTBatchKernel::Standard => Self::Standard,
            QmmTBatchKernel::Nax(dequant) => Self::Nax(dequant),
        }
    }
}

/// The qmm_t a batch of `m`×`n`×`k` matmuls runs: [`pick_qmm_t_kernel`]'s matrix-unit gate, else
/// the standard tile.
pub fn pick_qmm_t_batch_kernel(
    m: u32,
    fewest_rows: std::num::NonZeroU32,
    n: u32,
    k: u32,
    group: PackedGroupSize,
    is_nax: bool,
) -> QmmTBatchKernel {
    // NAX's 64×64 tiling wastes work and yields too few threadgroups at
    // tiny M: it regresses to ~0.8× vs SplitK at M=16 but wins (≥1.7×)
    // from M=32 up (see `nax_vs_standard_qmm_t_bench`). Gate it to
    // M ≥ 32 so very short prefills keep the SplitK/Standard path.
    // (Belt-and-suspenders: the production qmm_t buckets start at 64,
    // so this threshold isn't normally reached.)
    const NAX_MIN_M: u32 = 32;
    match is_nax && m >= NAX_MIN_M && k.is_multiple_of(64) && group.nax().is_some() {
        true => QmmTBatchKernel::Nax(NaxDequant::for_shape(fewest_rows, n, k)),
        false => QmmTBatchKernel::Standard,
    }
}

/// Threadgroup grid + threads-per-group for a picked qmm_t variant.
///
/// `qmm_t`: bm=bn=32, wm=wn=2 → group (32, 2, 2); grid
/// `(ceil(N/32), ceil(M/32), B)` (`quantized.cpp:720-721`).
///
/// `qmm_t_splitk`: same group; grid `(n_tiles, m_tiles, split_k)`
/// (`quantized.cpp:822-824`).
pub fn qmm_t_dispatch_shape(
    kernel: QmmTKernel,
    m: u32,
    n: u32,
    b: u32,
) -> ((u32, u32, u32), (u32, u32, u32)) {
    let (n_tiles, m_tiles) = (n.div_ceil(kernel.tile()), m.div_ceil(kernel.tile()));
    match kernel {
        // The threads follow the W-dequant schedule.
        QmmTKernel::Nax(dequant) => ((n_tiles, m_tiles, b), dequant.threads()),
        QmmTKernel::Standard => ((n_tiles, m_tiles, b), (32, 2, 2)),
        QmmTKernel::SplitK { split_k, .. } => ((n_tiles, m_tiles, split_k), (32, 2, 2)),
    }
}

/// Format the kernel symbol name. Matches the `INST_QMM_*` macros in
/// `shaders/quantized_qmm.metal`.
pub fn qmm_t_kernel_name(
    kernel: QmmTKernel,
    dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    group_size: u32,
    bits: u32,
    aligned_n: bool,
) -> String {
    let dtype = dtype.symbol_infix();
    let sdt = scale_dtype.symbol_infix();
    let aln = if aligned_n { "true" } else { "false" };
    match kernel {
        QmmTKernel::Standard => {
            format!("affine_qmm_t_{dtype}_s_{sdt}_gs_{group_size}_b_{bits}_alN_{aln}_batch_0",)
        }
        QmmTKernel::SplitK { .. } => {
            format!("affine_qmm_t_splitk_{dtype}_s_{sdt}_gs_{group_size}_b_{bits}_alN_{aln}",)
        }
        QmmTKernel::Nax(dequant) => {
            let stem = dequant.symbol_stem();
            format!("affine_{stem}_{dtype}_s_{sdt}_gs_{group_size}_b_{bits}_alN_{aln}_batch_0",)
        }
    }
}

/// `&'static str` view of [`qmm_t_kernel_name`] for the lowering pass
/// — see [`qmv_kernel_static_name`] for the analogous discussion.
/// `LoweredCommand::function` is `&'static str`; the table below
/// enumerates every entry the `INST_QMM_ALL` macro produces in
/// `shaders/quantized_qmm.metal`. `scale_dtype` is plumbed for
/// forward-compat with P11 — only `ScaleDtype::F16` is instantiated.
pub fn qmm_t_kernel_static_name(
    kernel: QmmTKernel,
    dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    bits: PackedBits,
    group: PackedGroupSize,
    aligned_n: bool,
) -> &'static str {
    // A split-K kernel names the int4 width it was picked for.
    let bits = match kernel {
        QmmTKernel::SplitK { bits, .. } => bits.affine(),
        _ => bits,
    };
    let (bits, group_size) = (bits.get(), group.get());
    let nax = match kernel {
        QmmTKernel::Nax(dequant) => Some(dequant),
        _ => None,
    };
    let key = (
        std::mem::discriminant(&kernel),
        nax,
        dtype,
        scale_dtype,
        group_size,
        aligned_n,
        bits,
    );
    use std::collections::HashMap;
    use std::sync::OnceLock;
    type Key = (
        std::mem::Discriminant<QmmTKernel>,
        Option<NaxDequant>,
        DequantDtype,
        ScaleDtype,
        u32,
        bool,
        u32,
    );
    static CACHE: OnceLock<std::sync::Mutex<HashMap<Key, &'static str>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    let mut guard = cache
        .lock()
        .expect("qmm_t_kernel_static_name cache poisoned");
    if let Some(&v) = guard.get(&key) {
        return v;
    }
    if matches!(kernel, QmmTKernel::Nax(_)) && group.nax().is_none() {
        panic!(
            "qmm_t_kernel_static_name: NAX dispatched with gs=32 — \
             `pick_qmm_t_kernel` should have routed to Standard"
        );
    }
    let owned = qmm_t_kernel_name(kernel, dtype, scale_dtype, group_size, bits, aligned_n);
    // SplitK kernel names lack the trailing `_batch_0` suffix —
    // `qmm_t_kernel_name` already handles that distinction.
    let leaked: &'static str = Box::leak(owned.into_boxed_str());
    guard.insert(key, leaked);
    leaked
}

/// The `qmm_n` instantiation tables `build.rs` generates beside the `.metal` lines it emits
/// (`QMM_N_FORMATS` / `QMM_N_NAX_FORMATS`): one list, read by the kernels and by Rust.
pub mod qmm_n {
    include!(concat!(env!("OUT_DIR"), "/qmm_n_kernels_generated.rs"));
}

/// The index of a dtype in the generated tables' `QMM_N_DTYPES` order (`f16`, `bf16`).
const fn act_ix(dtype: DequantDtype) -> usize {
    match dtype {
        DequantDtype::F16 => 0,
        DequantDtype::Bf16 => 1,
    }
}

/// The index of a scale dtype in the generated tables' `QMM_N_DTYPES` order.
const fn scale_ix(scale: ScaleDtype) -> usize {
    match scale {
        ScaleDtype::F16 => 0,
        ScaleDtype::Bf16 => 1,
    }
}

/// A format `affine_qmm_n` (`quantized_qmm.metal`, simdgroup) is instantiated at: a row of
/// [`qmm_n::AFFINE_QMM_N_FORMATS`], so its symbol is total.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct QmmN(usize);

impl QmmN {
    /// The kernel at a row of [`qmm_n::AFFINE_QMM_N_FORMATS`], the table Metal's un-absorbed MLA
    /// fold declares its formats by.
    pub fn at(row: scratchy_subtile::tape_folding::TableRow) -> Self {
        Self(row.get())
    }

    /// Its weight's width and group.
    pub fn format(self) -> (PackedBits, PackedGroupSize) {
        qmm_n::AFFINE_QMM_N_TYPED[self.0]
    }

    /// `affine_qmm_n_<act>_s_<scale>_gs_<gs>_b_<bits>_batch_0`.
    pub fn symbol(self, dtype: DequantDtype, scale: ScaleDtype) -> &'static str {
        qmm_n::AFFINE_QMM_N_SYMBOLS[self.0][act_ix(dtype)][scale_ix(scale)]
    }
}

/// A `qmm_n` on the matrix unit (`affine_qmm_n_nax`, `quantized_qmm_nax.metal`): the weight read
/// untransposed (`[K, N]`, groups along N) a 64×64×64 tile at a time, dequantized by the loader
/// schedule. A value holds a format of [`qmm_n::AFFINE_QMM_N_NAX_FORMATS`] and a matmul of whole
/// tiles along N and K.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct QmmNNax(usize);

impl QmmNNax {
    /// The output rows and columns one threadgroup's tile takes, and the K a step reduces.
    pub const TILE: u32 = NAX_QMM_TILE;

    /// The matrix unit's kernel at the simdgroup one's format, for an `n`-wide, `k`-deep matmul;
    /// `None` where it takes no such matmul.
    pub fn at(n: u32, k: u32, simdgroup: QmmN) -> Option<Self> {
        let format = qmm_n::AFFINE_QMM_N_TYPED[simdgroup.0];
        let whole = n.is_multiple_of(Self::TILE) && k.is_multiple_of(Self::TILE);
        whole
            .then(|| {
                qmm_n::AFFINE_QMM_N_NAX_TYPED
                    .iter()
                    .position(|f| *f == format)
            })
            .flatten()
            .map(Self)
    }

    /// Its grid over `m` rows, `n` columns and `heads` heads (grid z), and its threads.
    pub fn dispatch(m: u32, n: u32, heads: u32) -> ((u32, u32, u32), (u32, u32, u32)) {
        let grid = (n / Self::TILE, m.div_ceil(Self::TILE), heads);
        (grid, NaxDequant::Loader.threads())
    }

    /// `affine_qmm_n_nax_<act>_s_<scale>_gs_<gs>_b_<bits>_batch_0`.
    pub fn symbol(self, dtype: DequantDtype, scale: ScaleDtype) -> &'static str {
        qmm_n::AFFINE_QMM_N_NAX_SYMBOLS[self.0][act_ix(dtype)][scale_ix(scale)]
    }
}

// ─────────────────────────────────────────────────────────────────
// Small-M matrix-unit GEMM (NAX) — decode batches.
// ─────────────────────────────────────────────────────────────────

/// Step token counts the small-M matrix-unit GEMM (`affine_qmm_small_m_*`)
/// may serve on NAX devices — the runtime gate's range. Below, a matvec that
/// re-reads the weights a row costs no more than the matrix unit's padding
/// (base M5, Granite-3.3-2B's `qmv_fast`: 333 vs 346 µs of GEMM per layer at 3
/// tokens, 393 vs 343 at 4); above, a second M tile re-reads the weights and
/// NAX `qmm_t`'s 64-row tile wins (a 32-row tile loses too). Within it, a
/// bucket gets the twin only where its own matvec streams the weights more
/// than once (`route_small_m`): not the 4-token bucket's wide matvec (every K
/// but 64 and 128), so on a NAX device a 4-token step runs it only where its
/// matvec is quad.
pub const SMALL_M_TOKENS: std::ops::RangeInclusive<u32> = 4..=16;

/// Output columns per small-M threadgroup.
pub const SMALL_M_TILE_COLS: u32 = 16;

/// Simdgroups per small-M threadgroup, each summing its own share of the
/// K groups: one simdgroup per 16 columns left too few loads in flight
/// (Granite-3.3-2B's 512-wide k/v at 8 tokens: 23 µs vs 7 µs for
/// `qmv_fast` at 1). Base M5, Granite-3.3-2B decode TPOT at 4 / 8 / 16
/// sequences, ms: 1 → 21.5 / 24.5 / 34.2, 2 → 19.4 / 21.2 / 26.2,
/// 4 → 17.4 / 19.4 / 25.5, 8 → 17.4 / 19.3 / 26.4.
pub const SMALL_M_SIMDGROUPS: u32 = 4;

/// Rows per small-M threadgroup: the whole batch in the buckets up to 8
/// tokens, 16 in the larger ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SmallMTile {
    Rows8,
    Rows16,
}

impl SmallMTile {
    pub fn rows(self) -> u32 {
        match self {
            Self::Rows8 => 8,
            Self::Rows16 => 16,
        }
    }

    /// The tile of a bucket that can see a [`SMALL_M_TOKENS`] step: from the
    /// range's first count up to the 64-token bucket, the largest that serves
    /// the range under the default ladder. Whether the bucket takes the twin at
    /// all is its own matvec's (`route_small_m`).
    pub fn for_bucket(bucket_m: u32) -> Option<Self> {
        match bucket_m {
            m if m < *SMALL_M_TOKENS.start() || m > 64 => None,
            ..=8 => Some(Self::Rows8),
            _ => Some(Self::Rows16),
        }
    }
}

/// `affine_qmm_small_m_<act>_s_<scale>_gs_<gs>_b_4_tm_<rows>_tn_16_nsg_4`
/// (`quantized_qmm_nax.metal`).
pub fn small_m_kernel_static_name(
    dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    group_size: u32,
    tile: SmallMTile,
) -> &'static str {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (DequantDtype, ScaleDtype, u32, SmallMTile);
    static CACHE: OnceLock<Mutex<HashMap<Key, &'static str>>> = OnceLock::new();
    let mut guard = CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .expect("small_m_kernel_static_name cache poisoned");
    guard
        .entry((dtype, scale_dtype, group_size, tile))
        .or_insert_with(|| {
            Box::leak(
                format!(
                    "affine_qmm_small_m_{}_s_{}_gs_{group_size}_b_4_tm_{}_tn_{SMALL_M_TILE_COLS}_nsg_{SMALL_M_SIMDGROUPS}",
                    dtype.symbol_infix(),
                    scale_dtype.symbol_infix(),
                    tile.rows(),
                )
                .into_boxed_str(),
            )
        })
}

/// Rows of one W4A8 GEMM threadgroup (`affine_qmm_w4a8_*`, TM). Tiles of
/// 64+ rows collapse on the int8 lane (measured 4-6 TOPS vs ~17).
pub const W4A8_TILE_ROWS: u32 = 32;

/// The grouped (MoE) W4A8 GEMM's tile at every width. Each expert's slab
/// streams from DRAM for only its few rows a chunk; the narrower tile keeps
/// twice the threadgroups in flight to hide it (Qwen3.6, 64 rows an expert:
/// 3.3-3.5% faster a projection; Gemma-4's down, 128 rows: within 1%).
pub const W4A8_GROUPED_TILE: W4a8Tile = W4a8Tile::Cols64;

/// Columns of one W4A8 GEMM threadgroup: 128 over 4 simdgroups where N
/// allows it, else 64 over 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum W4a8Tile {
    Cols128,
    Cols64,
}

impl W4a8Tile {
    /// The widest tile that divides `n` (the kernel's N slices are static).
    pub fn for_n(n: u32) -> Option<Self> {
        if n.is_multiple_of(128) {
            Some(Self::Cols128)
        } else if n.is_multiple_of(64) {
            Some(Self::Cols64)
        } else {
            None
        }
    }

    pub fn cols(self) -> u32 {
        match self {
            Self::Cols128 => 128,
            Self::Cols64 => 64,
        }
    }

    pub fn simdgroups(self) -> u32 {
        match self {
            Self::Cols128 => 4,
            Self::Cols64 => 2,
        }
    }
}

/// The ways a split-K W4A8 GEMM (`affine_qmm_w4a8_splitk_*`) splits K: one 32 x 32 output tile
/// a threadgroup, this many simdgroups each multiplying every `ways()`-th 64-chunk of it, their
/// partial tiles summed through threadgroup memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum W4a8SplitK {
    Ways2,
    Ways4,
    Ways8,
}

impl W4a8SplitK {
    pub const ALL: [Self; 3] = [Self::Ways2, Self::Ways4, Self::Ways8];

    pub fn ways(self) -> u32 {
        match self {
            Self::Ways2 => 2,
            Self::Ways4 => 4,
            Self::Ways8 => 8,
        }
    }
}

/// Output columns of a split-K W4A8 threadgroup.
pub const W4A8_SPLIT_K_COLS: u32 = 32;

/// The simdgroups a W4A8 GEMM's grid keeps in flight before it stops splitting K: 16 a core of
/// the fewest the wide class holds. The tiled GEMM runs one simdgroup a 32 x 32 output tile over
/// all of K, so a narrow N or a long K at one row tile leaves a 40-core M5 Max short of loads in
/// flight (Qwen3.8-27B's 32-row verify, `w4a8_splitk_probe_test`, µs tiled / split: MLP down
/// 5120 x 17408, 160 simdgroups, 340 / 123 at 4 ways; o_proj 5120 x 6144 100 / 50; k and v
/// 1024 x 5120, 32 simdgroups, 80 / 18 at 8 ways; gate/up 17408 x 5120, 544, 140 / 140 at 2).
pub const W4A8_SPLIT_K_MIN_SIMDGROUPS: u32 = 16 * crate::tape::lowered::M5_WIDE_MIN_CORES;

/// The widest one row tile a W4A8 GEMM splits K at: past it the tiled grid's columns alone hide
/// the loads (the 27B's lm_head, 248320 x 5120, 7760 tiles: 1809 µs tiled, 1616 at 4 ways in the
/// probe, but within noise in the tape — 1.79 / 1.75 ms — where it is one dispatch a cycle; kept
/// tiled). A row tile already at [`W4A8_SPLIT_K_MIN_SIMDGROUPS`] but under this still pays for 4
/// ways, not 2: its tiled simdgroup walks every K chunk in series, and four of them in flight hide
/// the chunk loads two do not (gate/up 17408 x 5120, 544 tiles, in the probe at 32 rows tiled /
/// 2 / 4 ways: 145 / 183 / 169 µs, DRAM-cold the weights only; in the 64-row tape, its activation
/// fresh, 22.07 / 20.75 ms a cycle at 4 ways, 291 / 309 GB/s).
pub const W4A8_SPLIT_K_MAX_ROW_TILE: u32 = 4096;

/// The most rows a bucket splitting K has: two row tiles. Its grid scales with the step's live
/// rows, so the split is weighed at one row tile (a 4-way 8-token verify in the 64-row bucket),
/// and costs little where two run (the probe at 64 rows, tiled / the one-tile pick: down 307 /
/// 220, gdn qkv 10240 x 5120 137 / 145). At four row tiles and past, the tiled grid's own rows
/// fill the cores and the split's partial tiles only cost (128 rows: down 366 / 408).
pub const W4A8_SPLIT_K_MAX_ROWS: u32 = 2 * W4A8_TILE_ROWS;

/// Rows of the small-M step's W4A8 tile ([`W4a8Gemm::SmallM`]): the most tokens a
/// [`SMALL_M_TOKENS`] step has.
pub const W4A8_SMALL_M_ROWS: u32 = 16;
const _: () = assert!(W4A8_SMALL_M_ROWS == *SMALL_M_TOKENS.end());

/// The row tile of a split-K W4A8 GEMM: the bucket's [`W4A8_TILE_ROWS`], or the small-M step's
/// [`W4A8_SMALL_M_ROWS`] (the shader's two `TM` instantiations).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum W4a8SplitRows {
    Bucket,
    SmallM,
}

impl W4a8SplitRows {
    pub fn rows(self) -> u32 {
        match self {
            Self::Bucket => W4A8_TILE_ROWS,
            Self::SmallM => W4A8_SMALL_M_ROWS,
        }
    }
}

/// The fewest ways the small-M step's W4A8 tile splits K: its 16 rows give each 64-chunk half
/// the 32-row tile's multiplies to hide that chunk's loads behind, and at 2 ways it streams short
/// of 4 even where the grid already fills the cores (`small_m_verify_probe_test`, 40-core M5
/// Max, 16 rows, µs at 2 / 4 ways: lm_head 248320 x 5120, 7760 tiles, 1626 / 1361; gate/up
/// 17408 x 5120 173 / 151; MLP down 5120 x 17408 210 / 146).
pub const W4A8_SMALL_M_MIN_WAYS: W4a8SplitK = W4a8SplitK::Ways4;

/// The widest bucket a full row tile's small-M GEMM splits K 8 ways in ([`W4a8Gemm::for_small_m`]).
pub const W4A8_SMALL_M_EIGHT_WAYS_ROWS: u32 = 8;

/// A dense W4A8 GEMM's kernel: the tiled GEMM, its split-K twin, or the split-K GEMM over the
/// 16 rows of a small-M step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum W4a8Gemm {
    Tiled(W4a8Tile),
    SplitK(W4a8SplitK),
    /// [`W4A8_SMALL_M_ROWS`] rows a threadgroup, K split as [`W4a8Gemm::SplitK`]'s: the
    /// small-M twin of a W4A8 bucket's GEMM on the wide class (`route_small_m`). A
    /// [`SMALL_M_TOKENS`] step in a 32-row tile pads it at least 2x; the bf16 small-M GEMM
    /// re-reads its bf16 activation twice a 16-column tile (7 bytes a weight byte, ~2 TB/s from
    /// cache: Qwen3.8-27B's 16-row verify streamed 281 GB/s on every shape, lm_head included),
    /// where this tile reads the int8 pre-pass's once a 32-column one.
    SmallM(W4a8SplitK),
}

impl W4a8Gemm {
    /// The kernel of an `n`-column, `k`-deep GEMM in a `bucket_m`-row bucket (a multiple of
    /// [`W4A8_TILE_ROWS`]) on a chip of `class`: on the wide class, in a bucket of at most
    /// [`W4A8_SPLIT_K_MAX_ROWS`] whose one row tile is narrower than
    /// [`W4A8_SPLIT_K_MAX_ROW_TILE`], split K the fewest ways that bring one row tile's grid to
    /// [`W4A8_SPLIT_K_MIN_SIMDGROUPS`], at least 4 where it already holds them (at most 8, and no
    /// more than K has 64-chunks); elsewhere the widest tile. Unmeasured below the wide
    /// class, whose fewer cores the tiled grid fills sooner.
    pub fn for_shape(
        tile: W4a8Tile,
        n: u32,
        k: u32,
        bucket_m: u32,
        class: crate::tape::lowered::GenClass,
    ) -> Self {
        let row_tile = n / W4A8_SPLIT_K_COLS;
        if class != crate::tape::lowered::GenClass::M5Wide
            || bucket_m > W4A8_SPLIT_K_MAX_ROWS
            || !n.is_multiple_of(W4A8_SPLIT_K_COLS)
            || row_tile >= W4A8_SPLIT_K_MAX_ROW_TILE
        {
            return Self::Tiled(tile);
        }
        let mut fits = W4a8SplitK::ALL.into_iter().filter(|s| s.ways() <= k / 64);
        let fill = fits.clone().find(|s| {
            row_tile * s.ways() >= W4A8_SPLIT_K_MIN_SIMDGROUPS
                && (row_tile < W4A8_SPLIT_K_MIN_SIMDGROUPS || *s >= W4a8SplitK::Ways4)
        });
        match fill.or_else(|| fits.next_back()) {
            Some(split) => Self::SplitK(split),
            None => Self::Tiled(tile),
        }
    }

    /// The small-M step's kernel of an `n`-column, `k`-deep GEMM: split K the fewest ways from
    /// [`W4A8_SMALL_M_MIN_WAYS`] that bring its one row tile's grid to
    /// [`W4A8_SPLIT_K_MIN_SIMDGROUPS`] (at most 8, and no more than K has 64-chunks); `None`
    /// where `n` is not a multiple of its 32 columns or K has fewer chunks than the fewest ways.
    /// At 16 rows (`small_m_verify_probe_test`, µs at 4 / 8 ways): k and v 1024 x 5120, 32
    /// tiles, 23.8 / 16.4; gdn z 6144 x 5120, 192 tiles, 52.6 / 58.4.
    pub fn for_small_m(n: u32, k: u32, bucket_m: u32) -> Option<Self> {
        if !n.is_multiple_of(W4A8_SPLIT_K_COLS) {
            return None;
        }
        let tiles = n / W4A8_SPLIT_K_COLS;
        let mut fits = (W4a8SplitK::ALL.into_iter())
            .filter(|s| *s >= W4A8_SMALL_M_MIN_WAYS && s.ways() <= k / 64);
        // In the 8-row bucket (one verify lane), every row tile 4 ways already fill takes 8, not 4:
        // its tiles walk K in series, and 8 in flight hide the chunk loads 4 do not. Qwen3.8-27B +
        // DFlash2, `scr bench serve`, 64 ShareGPT prompts, 1 request: 79.5 tok/s at 4 ways, 82.0 at
        // 8 over every such tile, 79.8 at 8 over only the tiles that fill the cores at 1 way (gate/up,
        // lm_head). The 2-lane verify's 64-row bucket keeps 4 (149.2 -> 145.4 tok/s at 8).
        let fill = (fits.clone()).find(|s| {
            tiles * s.ways() >= W4A8_SPLIT_K_MIN_SIMDGROUPS
                && (bucket_m > W4A8_SMALL_M_EIGHT_WAYS_ROWS
                    || tiles * W4a8SplitK::Ways4.ways() < W4A8_SPLIT_K_MIN_SIMDGROUPS
                    || s.ways() >= 8)
        });
        fill.or_else(|| fits.next_back()).map(Self::SmallM)
    }

    pub fn cols(self) -> u32 {
        match self {
            Self::Tiled(tile) => tile.cols(),
            Self::SplitK(_) | Self::SmallM(_) => W4A8_SPLIT_K_COLS,
        }
    }

    /// Rows a threadgroup: the bucket's tile, [`W4A8_TILE_ROWS`], or the small-M step's.
    pub fn rows(self) -> u32 {
        match self {
            Self::Tiled(_) | Self::SplitK(_) => W4a8SplitRows::Bucket.rows(),
            Self::SmallM(_) => W4a8SplitRows::SmallM.rows(),
        }
    }

    pub fn simdgroups(self) -> u32 {
        match self {
            Self::Tiled(tile) => tile.simdgroups(),
            Self::SplitK(split) | Self::SmallM(split) => split.ways(),
        }
    }

    /// The kernel's symbol: [`qmm_w4a8_static_name`] (dense rows) or
    /// [`qmm_w4a8_splitk_static_name`] at the kernel's rows.
    pub fn static_name(
        self,
        dtype: DequantDtype,
        scale_dtype: ScaleDtype,
        group_size: u32,
    ) -> &'static str {
        match self {
            Self::Tiled(tile) => {
                qmm_w4a8_static_name(W4a8Rows::Dense, dtype, scale_dtype, group_size, tile)
            }
            Self::SplitK(split) => qmm_w4a8_splitk_static_name(
                dtype,
                scale_dtype,
                group_size,
                split,
                W4a8SplitRows::Bucket,
            ),
            Self::SmallM(split) => qmm_w4a8_splitk_static_name(
                dtype,
                scale_dtype,
                group_size,
                split,
                W4a8SplitRows::SmallM,
            ),
        }
    }
}

/// The paired split-K W4A8 GEMM's symbol (`affine_qmm_w4a8_splitk_pair_*`): two tensors of one
/// activation in one dispatch, each tile its own tensor's split-K tile. `None` for a tiled kernel,
/// which has no paired twin.
pub fn qmm_w4a8_pair_static_name(
    kernel: W4a8Gemm,
    dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    group_size: u32,
) -> Option<&'static str> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (W4a8Gemm, DequantDtype, ScaleDtype, u32);
    static CACHE: OnceLock<Mutex<HashMap<Key, &'static str>>> = OnceLock::new();
    let (act, scale) = (dtype.symbol_infix(), scale_dtype.symbol_infix());
    let name = match kernel {
        W4a8Gemm::Tiled(_) => return None,
        W4a8Gemm::SplitK(split) => format!(
            "affine_qmm_w4a8_splitk_pair_{act}_s_{scale}_gs_{group_size}_tn_{W4A8_SPLIT_K_COLS}_ks_{}",
            split.ways(),
        ),
        W4a8Gemm::SmallM(split) => format!(
            "affine_qmm_w4a8_splitk_pair_{act}_s_{scale}_gs_{group_size}_tm_{W4A8_SMALL_M_ROWS}_tn_{W4A8_SPLIT_K_COLS}_ks_{}",
            split.ways(),
        ),
    };
    let mut guard = (CACHE.get_or_init(|| Mutex::new(HashMap::new())).lock())
        .expect("qmm_w4a8_pair_static_name cache poisoned");
    Some(
        guard
            .entry((kernel, dtype, scale_dtype, group_size))
            .or_insert_with(|| Box::leak(name.into_boxed_str())),
    )
}

/// Scratch the W4A8 pre-pass writes for an `m x k` activation: int8
/// `xq[m][k]`, then float2 `(scale, scale * sum)` per (row, 64-chunk).
pub fn w4a8_scratch_bytes(m: u32, k: u32) -> u32 {
    m * k + m * (k / 64) * 8
}

/// Which rows a W4A8 pair runs over: a GEMM's own `M` rows, or the MoE
/// grouped layout's padded rows (each 32-row tile one expert's, sentinel
/// rows and tiles skipped — the `affine_gather_*` kernels).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum W4a8Rows {
    Dense,
    Grouped,
}

impl W4a8Rows {
    fn prefix(self) -> &'static str {
        match self {
            Self::Dense => "affine_",
            Self::Grouped => "affine_gather_",
        }
    }
}

/// A kernel's `_s_` infix for weights stored `format`: their scales' own dtype — the model's float
/// scale dtype, or `e8m0` for MXFP4's exponent bytes.
pub fn codes_scale_infix(
    format: crate::tape::codes::CodesFormat,
    scale_dtype: ScaleDtype,
) -> &'static str {
    match format.scale() {
        crate::tape::codes::CodesScale::Float => scale_dtype.symbol_infix(),
        crate::tape::codes::CodesScale::E8m0 => "e8m0",
    }
}

/// `affine_[gather_]w4a8_quant_<dtype>`.
pub fn w4a8_quant_static_name(rows: W4a8Rows, dtype: DequantDtype) -> &'static str {
    match (rows, dtype) {
        (W4a8Rows::Dense, DequantDtype::F16) => "affine_w4a8_quant_f16",
        (W4a8Rows::Dense, DequantDtype::Bf16) => "affine_w4a8_quant_bf16",
        (W4a8Rows::Grouped, DequantDtype::F16) => "affine_gather_w4a8_quant_f16",
        (W4a8Rows::Grouped, DequantDtype::Bf16) => "affine_gather_w4a8_quant_bf16",
    }
}

/// The act the fused grouped pre-pass (`affine_gather_w4a8_quant_<act>_<dtype>`)
/// applies as it quantizes: a gated expert's `act(gate) * up`, or an ungated
/// expert's `act(up)` with the gate binding holding the up's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum W4a8Act {
    Silu,
    Gelu,
    SwigluOai,
    /// `relu(x)²` — the ungated expert's one in-projection.
    Relu2,
}

/// `affine_gather_w4a8_quant_<act>_<dtype>` — the grouped act fused into the
/// W4A8 pre-pass, skipping the bf16 intermediate the separated pair wrote and
/// re-read.
pub fn w4a8_act_quant_static_name(act: W4a8Act, dtype: DequantDtype) -> &'static str {
    match (act, dtype) {
        (W4a8Act::Silu, DequantDtype::F16) => "affine_gather_w4a8_quant_silu_f16",
        (W4a8Act::Silu, DequantDtype::Bf16) => "affine_gather_w4a8_quant_silu_bf16",
        (W4a8Act::Gelu, DequantDtype::F16) => "affine_gather_w4a8_quant_gelu_f16",
        (W4a8Act::Gelu, DequantDtype::Bf16) => "affine_gather_w4a8_quant_gelu_bf16",
        (W4a8Act::SwigluOai, DequantDtype::F16) => "affine_gather_w4a8_quant_swiglu_oai_f16",
        (W4a8Act::SwigluOai, DequantDtype::Bf16) => "affine_gather_w4a8_quant_swiglu_oai_bf16",
        (W4a8Act::Relu2, DequantDtype::F16) => "affine_gather_w4a8_quant_relu2_f16",
        (W4a8Act::Relu2, DequantDtype::Bf16) => "affine_gather_w4a8_quant_relu2_bf16",
    }
}

/// `affine_[gather_]qmm_w4a8_<dtype>_s_<scale>_gs_<gs>_tn_<cols>_nsg_<simdgroups>`.
pub fn qmm_w4a8_static_name(
    rows: W4a8Rows,
    dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    group_size: u32,
    tile: W4a8Tile,
) -> &'static str {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (W4a8Rows, DequantDtype, ScaleDtype, u32, W4a8Tile);
    static CACHE: OnceLock<Mutex<HashMap<Key, &'static str>>> = OnceLock::new();
    let mut guard = CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .expect("qmm_w4a8_static_name cache poisoned");
    guard
        .entry((rows, dtype, scale_dtype, group_size, tile))
        .or_insert_with(|| {
            Box::leak(
                format!(
                    "{}qmm_w4a8_{}_s_{}_gs_{group_size}_tn_{}_nsg_{}",
                    rows.prefix(),
                    dtype.symbol_infix(),
                    scale_dtype.symbol_infix(),
                    tile.cols(),
                    tile.simdgroups(),
                )
                .into_boxed_str(),
            )
        })
}

/// The output columns a split-K MXFP4 W4A8 threadgroup covers (`mxfp4_gather_qmm_w4a8_splitk`):
/// each simdgroup stages its own 64-chunk of them as int8s.
pub const MXFP4_SPLITK_COLS: u32 = 32;

/// The ways the MXFP4 grouped W4A8 GEMM splits K. Base M5, gpt-oss-20b OptiQ's 64-token prefill
/// (its 72 expert GEMMs): 4 ways 114-122 ms, 8 ways 127-144 ms, the threadgroup-tiled kernel 118-128
/// ms; 64 columns at 4 ways 221-239 ms.
pub const MXFP4_GROUPED_SPLIT: W4a8SplitK = W4a8SplitK::Ways4;

/// The MXFP4 grouped W4A8 GEMM split over K (`mxfp4_gather_qmm_w4a8_splitk`):
/// [`MXFP4_SPLITK_COLS`] output columns a threadgroup, `split`'s simdgroups each decoding and
/// multiplying every `ways()`-th 64-chunk. The symbol is `codes`' own: its mode, its scale's
/// infix ([`codes_scale_infix`]) and its group.
pub fn mxfp4_gather_qmm_w4a8_splitk_static_name(
    dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    codes: crate::tape::codes::Codes,
    split: W4a8SplitK,
) -> &'static str {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (
        DequantDtype,
        ScaleDtype,
        crate::tape::codes::Codes,
        W4a8SplitK,
    );
    static CACHE: OnceLock<Mutex<HashMap<Key, &'static str>>> = OnceLock::new();
    let mut guard = CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .expect("mxfp4_gather_qmm_w4a8_splitk_static_name cache poisoned");
    guard
        .entry((dtype, scale_dtype, codes, split))
        .or_insert_with(|| {
            Box::leak(
                format!(
                    "{}_gather_qmm_w4a8_splitk_{}_s_{}_gs_{}_tn_{MXFP4_SPLITK_COLS}_ks_{}",
                    codes.format().mode(),
                    dtype.symbol_infix(),
                    codes_scale_infix(codes.format(), scale_dtype),
                    codes.group().get(),
                    split.ways(),
                )
                .into_boxed_str(),
            )
        })
}

/// The ways [`qmm_w8a8_splitk_static_name`]'s GEMM splits K. Base M5, µs at 2 / 4 / 8 ways
/// against the bf16 NAX 8-bit GEMM it replaces, gpt-oss's 8-bit attention (q 4096 x 2880,
/// k/v 512 x 2880, o 2880 x 4096; the pre-pass 11-14 at 64 rows, one an activation):
/// 64 rows q 128 / 134 / 134 vs 170, k/v 46 / 59 / 62 vs 52, o 128 / 124 / 123 vs 147;
/// 512 rows q 978 / 901 / 967 vs 925, o 971 / 883 / 956 vs 1004;
/// 2048 rows q 3808 / 3706 / 5490 vs 3842, o 3827 / 3706 / 5565 vs 4654.
pub const W8A8_SPLIT: W4a8SplitK = W4a8SplitK::Ways4;

/// `affine_qmm_w8a8_splitk_<dtype>_s_<scale>_gs_<gs>_tn_32_ks_<ways>`: the 8-bit W8A8 GEMM split
/// over K on the matrix unit, the W4A8 pre-pass's int8 rows against its codes as written,
/// recentred to int8 as each chunk stages.
pub fn qmm_w8a8_splitk_static_name(
    dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    group_size: u32,
    split: W4a8SplitK,
) -> &'static str {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (DequantDtype, ScaleDtype, u32, W4a8SplitK);
    static CACHE: OnceLock<Mutex<HashMap<Key, &'static str>>> = OnceLock::new();
    let mut guard = CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .expect("qmm_w8a8_splitk_static_name cache poisoned");
    guard
        .entry((dtype, scale_dtype, group_size, split))
        .or_insert_with(|| {
            Box::leak(
                format!(
                    "affine_qmm_w8a8_splitk_{}_s_{}_gs_{group_size}_tn_{W4A8_SPLIT_K_COLS}_ks_{}",
                    dtype.symbol_infix(),
                    scale_dtype.symbol_infix(),
                    split.ways(),
                )
                .into_boxed_str(),
            )
        })
}

/// `affine_qmm_w4a8_splitk_<dtype>_s_<scale>_gs_<gs>_tn_32_ks_<ways>` at the bucket's rows,
/// `..._gs_<gs>_tm_16_tn_32_ks_<ways>` at the small-M step's — dense rows only.
pub fn qmm_w4a8_splitk_static_name(
    dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    group_size: u32,
    split: W4a8SplitK,
    rows: W4a8SplitRows,
) -> &'static str {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (DequantDtype, ScaleDtype, u32, W4a8SplitK, W4a8SplitRows);
    static CACHE: OnceLock<Mutex<HashMap<Key, &'static str>>> = OnceLock::new();
    let tm = match rows {
        W4a8SplitRows::Bucket => String::new(),
        W4a8SplitRows::SmallM => format!("_tm_{W4A8_SMALL_M_ROWS}"),
    };
    let mut guard = CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .expect("qmm_w4a8_splitk_static_name cache poisoned");
    guard
        .entry((dtype, scale_dtype, group_size, split, rows))
        .or_insert_with(|| {
            Box::leak(
                format!(
                    "affine_qmm_w4a8_splitk_{}_s_{}_gs_{group_size}{tm}_tn_{W4A8_SPLIT_K_COLS}_ks_{}",
                    dtype.symbol_infix(),
                    scale_dtype.symbol_infix(),
                    split.ways(),
                )
                .into_boxed_str(),
            )
        })
}

/// Compute-aware variant. When `compute_dtype != dtype`, picks the
/// extended `affine_qmm_t_<act>_c_<compute>_s_<scale>_*` symbol. Only
/// the (Bf16-act, F16-compute) combo is currently instantiated — used
/// on Apple7 (M1) where bf16 simdgroup MMAs are slow-path emulation.
/// Falls back to [`qmm_t_kernel_static_name`] when compute == act.
pub fn qmm_t_kernel_static_name_with_compute(
    kernel: QmmTKernel,
    act_dtype: DequantDtype,
    compute_dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    bits: PackedBits,
    group_size: PackedGroupSize,
    aligned_n: bool,
) -> &'static str {
    if compute_dtype == act_dtype {
        return qmm_t_kernel_static_name(
            kernel,
            act_dtype,
            scale_dtype,
            bits,
            group_size,
            aligned_n,
        );
    }
    // The mixed-compute (`_c_f16_`) match below is instantiated for bits=4
    // ONLY and its arms omit `bits` from the key, so a non-4-bit weight would
    // silently resolve to a wrong `_b_4_` symbol (8-bit decoded as 4-bit →
    // garbage). There is no mixed-compute kernel for other widths, so fall
    // back to the same-compute name (which threads `bits`); callers must not
    // request a compute-flip for bits!=4 (see the `bits_v == 4` gate on the
    // M1 f16 flip in lowering). This makes the mis-dispatch structurally
    // impossible rather than a release-elided debug_assert.
    if bits != PackedBits::B4 {
        return qmm_t_kernel_static_name(
            kernel,
            act_dtype,
            scale_dtype,
            bits,
            group_size,
            aligned_n,
        );
    }
    use DequantDtype::*;
    use ScaleDtype as S;
    match (
        kernel,
        act_dtype,
        compute_dtype,
        scale_dtype,
        group_size.get(),
        aligned_n,
    ) {
        // ── qmm_t Standard, bf16-act + f16-compute ───────────────
        (QmmTKernel::Standard, Bf16, F16, S::F16, 32, true) => {
            "affine_qmm_t_bf16_c_f16_s_f16_gs_32_b_4_alN_true_batch_0"
        }
        (QmmTKernel::Standard, Bf16, F16, S::F16, 32, false) => {
            "affine_qmm_t_bf16_c_f16_s_f16_gs_32_b_4_alN_false_batch_0"
        }
        (QmmTKernel::Standard, Bf16, F16, S::F16, 64, true) => {
            "affine_qmm_t_bf16_c_f16_s_f16_gs_64_b_4_alN_true_batch_0"
        }
        (QmmTKernel::Standard, Bf16, F16, S::F16, 64, false) => {
            "affine_qmm_t_bf16_c_f16_s_f16_gs_64_b_4_alN_false_batch_0"
        }
        (QmmTKernel::Standard, Bf16, F16, S::F16, 128, true) => {
            "affine_qmm_t_bf16_c_f16_s_f16_gs_128_b_4_alN_true_batch_0"
        }
        (QmmTKernel::Standard, Bf16, F16, S::F16, 128, false) => {
            "affine_qmm_t_bf16_c_f16_s_f16_gs_128_b_4_alN_false_batch_0"
        }
        // ── qmm_t SplitK, bf16-act + f16-compute ─────────────────
        (QmmTKernel::SplitK { .. }, Bf16, F16, S::F16, 32, true) => {
            "affine_qmm_t_splitk_bf16_c_f16_s_f16_gs_32_b_4_alN_true"
        }
        (QmmTKernel::SplitK { .. }, Bf16, F16, S::F16, 32, false) => {
            "affine_qmm_t_splitk_bf16_c_f16_s_f16_gs_32_b_4_alN_false"
        }
        (QmmTKernel::SplitK { .. }, Bf16, F16, S::F16, 64, true) => {
            "affine_qmm_t_splitk_bf16_c_f16_s_f16_gs_64_b_4_alN_true"
        }
        (QmmTKernel::SplitK { .. }, Bf16, F16, S::F16, 64, false) => {
            "affine_qmm_t_splitk_bf16_c_f16_s_f16_gs_64_b_4_alN_false"
        }
        (QmmTKernel::SplitK { .. }, Bf16, F16, S::F16, 128, true) => {
            "affine_qmm_t_splitk_bf16_c_f16_s_f16_gs_128_b_4_alN_true"
        }
        (QmmTKernel::SplitK { .. }, Bf16, F16, S::F16, 128, false) => {
            "affine_qmm_t_splitk_bf16_c_f16_s_f16_gs_128_b_4_alN_false"
        }
        // ── qmm_t Standard, bf16-act + f16-compute + bf16-scale ──
        (QmmTKernel::Standard, Bf16, F16, S::Bf16, 32, true) => {
            "affine_qmm_t_bf16_c_f16_s_bf16_gs_32_b_4_alN_true_batch_0"
        }
        (QmmTKernel::Standard, Bf16, F16, S::Bf16, 32, false) => {
            "affine_qmm_t_bf16_c_f16_s_bf16_gs_32_b_4_alN_false_batch_0"
        }
        (QmmTKernel::Standard, Bf16, F16, S::Bf16, 64, true) => {
            "affine_qmm_t_bf16_c_f16_s_bf16_gs_64_b_4_alN_true_batch_0"
        }
        (QmmTKernel::Standard, Bf16, F16, S::Bf16, 64, false) => {
            "affine_qmm_t_bf16_c_f16_s_bf16_gs_64_b_4_alN_false_batch_0"
        }
        (QmmTKernel::Standard, Bf16, F16, S::Bf16, 128, true) => {
            "affine_qmm_t_bf16_c_f16_s_bf16_gs_128_b_4_alN_true_batch_0"
        }
        (QmmTKernel::Standard, Bf16, F16, S::Bf16, 128, false) => {
            "affine_qmm_t_bf16_c_f16_s_bf16_gs_128_b_4_alN_false_batch_0"
        }
        // ── qmm_t SplitK, bf16-act + f16-compute + bf16-scale ────
        (QmmTKernel::SplitK { .. }, Bf16, F16, S::Bf16, 32, true) => {
            "affine_qmm_t_splitk_bf16_c_f16_s_bf16_gs_32_b_4_alN_true"
        }
        (QmmTKernel::SplitK { .. }, Bf16, F16, S::Bf16, 32, false) => {
            "affine_qmm_t_splitk_bf16_c_f16_s_bf16_gs_32_b_4_alN_false"
        }
        (QmmTKernel::SplitK { .. }, Bf16, F16, S::Bf16, 64, true) => {
            "affine_qmm_t_splitk_bf16_c_f16_s_bf16_gs_64_b_4_alN_true"
        }
        (QmmTKernel::SplitK { .. }, Bf16, F16, S::Bf16, 64, false) => {
            "affine_qmm_t_splitk_bf16_c_f16_s_bf16_gs_64_b_4_alN_false"
        }
        (QmmTKernel::SplitK { .. }, Bf16, F16, S::Bf16, 128, true) => {
            "affine_qmm_t_splitk_bf16_c_f16_s_bf16_gs_128_b_4_alN_true"
        }
        (QmmTKernel::SplitK { .. }, Bf16, F16, S::Bf16, 128, false) => {
            "affine_qmm_t_splitk_bf16_c_f16_s_bf16_gs_128_b_4_alN_false"
        }
        // NAX path: don't override compute dtype — Apple9 has hardware
        // bf16 acceleration via the matrix unit, no fast-path needed.
        (QmmTKernel::Nax(_), _, _, _, _, _) => panic!(
            "qmm_t_kernel_static_name_with_compute: NAX path doesn't need a compute override"
        ),
        _ => panic!(
            "qmm_t_kernel_static_name_with_compute: unsupported (act={act_dtype:?}, \
             compute={compute_dtype:?}, scale={scale_dtype:?}, gs={}) — only \
             (Bf16, F16, F16) is instantiated for the M1 fast-path",
            group_size.get()
        ),
    }
}

// ─────────────────────────────────────────────────────────────────
// SplitK reduce dispatcher — port of MLX's
// `strided_reduce_general_dispatch` invocation at
// `quantized.cpp:861`. Reduces the [split_k, M, N] intermediate
// `affine_qmm_t_splitk` produces down to the final [M, N] output by
// summing along axis 0.
//
// Backed by `splitk_reduce_sum_<dtype>` in
// `shaders/quantized_splitk_reduce.metal`. Function constants 0/1/2
// hold (M, N, split_k) — same `[[function_constant(N)]]` pattern
// used by qmv/qmm_t for dispatch readiness.
// ─────────────────────────────────────────────────────────────────

/// Format the splitk-reduce kernel symbol. Matches the
/// `INST_REDUCE` macros in `shaders/quantized_splitk_reduce.metal`.
pub fn splitk_reduce_kernel_static_name(dtype: DequantDtype) -> &'static str {
    match dtype {
        DequantDtype::F16 => "splitk_reduce_sum_f16",
        DequantDtype::Bf16 => "splitk_reduce_sum_bf16",
    }
}

// ─────────────────────────────────────────────────────────────────
// Prefill-bucket qmm_n dispatcher — port of `quantized.cpp:680
// qmm()` (transpose=false branch). Used when `M >= vector_limit`
// AND transpose=false (which for MLX means `vector_limit = 4`
// flat per `quantized.cpp:1409`; scratchy mirrors that for the
// transpose=false matmul branch). No SplitK variant for qmm_n in
// MLX (only qmm_t has splitk per `quantized.cpp:1413`).
// ─────────────────────────────────────────────────────────────────

/// Format the qmm_n kernel symbol. Matches the `INST_QMM_N` macro in
/// `shaders/quantized_qmm.metal`.
pub fn qmm_n_kernel_name(
    dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    group_size: u32,
    bits: u32,
) -> String {
    let dtype = dtype.symbol_infix();
    let sdt = scale_dtype.symbol_infix();
    format!("affine_qmm_n_{dtype}_s_{sdt}_gs_{group_size}_b_{bits}_batch_0")
}

/// Threadgroup grid + threads-per-group for qmm_n. Matches MLX
/// `quantized.cpp:720-721`: bm=bn=32, wm=wn=2 → group (32, 2, 2);
/// grid `(ceil(N/32), ceil(M/32), B)`.
pub fn qmm_n_dispatch_shape(m: u32, n: u32, b: u32) -> ((u32, u32, u32), (u32, u32, u32)) {
    let n_tiles = n.div_ceil(32);
    let m_tiles = m.div_ceil(32);
    ((n_tiles, m_tiles, b), (32, 2, 2))
}

// ─────────────────────────────────────────────────────────────────
// Decode-bucket qvm / qvm_split_k dispatcher — port of
// `quantized.cpp:419 qvm()` + `:298 qvm_split_k()`. Fires when
// M < vector_limit AND transpose=false (the matvec-transpose=false
// branch at `:1444-1453`):
//   K <  1024  →  qvm
//   K >= 1024  →  qvm_split_k (split_k = K > 8192 ? 32 : 8)
// ─────────────────────────────────────────────────────────────────

/// Picked qvm variant for a given `(M, N, K)` shape (matvec
/// transpose=false branch). Mirrors `QuantizedMatmul::eval_gpu`
/// at `quantized.cpp:1445-1452`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QvmKernel {
    /// `affine_qvm_*_batch_0` — K < 1024. MLX `qvm` at
    /// `quantized.cpp:419`.
    Standard,
    /// `affine_qvm_split_k_*` — K >= 1024. MLX `qvm_split_k` at
    /// `quantized.cpp:298`; `split_k = K > 8192 ? 32 : 8` and
    /// `split_D = ceil(K / split_k)`.
    SplitK {
        split_k: u32,
        k_partition_size: u32,
        final_block_size: u32,
    },
}

/// Pick the right qvm variant for `(M, N, K)`. Mirrors MLX's
/// transpose=false matvec routing at `quantized.cpp:1444-1453`:
///
/// ```text
/// if (K < 1024)  qvm(...)
/// else           qvm_split_k(...)
///   split_k = K > 8192 ? 32 : 8
///   split_D = ceil(K / split_k)
///   final_block_size = K - (split_k - 1) * split_D
/// ```
pub fn pick_qvm_kernel(k: u32) -> QvmKernel {
    if k < 1024 {
        QvmKernel::Standard
    } else {
        let split_k: u32 = if k > 8192 { 32 } else { 8 };
        let split_d = k.div_ceil(split_k);
        let final_block_size = k - (split_k - 1) * split_d;
        QvmKernel::SplitK {
            split_k,
            k_partition_size: split_d,
            final_block_size,
        }
    }
}

/// Threadgroup grid + threads-per-group for a picked qvm variant.
/// Matches MLX's dispatch:
///
/// qvm (`quantized.cpp:438-439`):
///   group (bk=32, num_simdgroups=2, 1); grid (M, (N+bn-1)/bn, B)
///   where `bn = min(group_size, 32) * 2`.
///
/// qvm_split_k (`quantized.cpp:322-323`):
///   group (bk=32, num_simdgroups=2, 1); grid (M, N/bn, B*split_k).
pub fn qvm_dispatch_shape(
    kernel: QvmKernel,
    m: u32,
    n: u32,
    b: u32,
    group_size: u32,
) -> ((u32, u32, u32), (u32, u32, u32)) {
    let bn: u32 = group_size.min(32) * 2; // 64 for gs ∈ {32, 64, 128}
    match kernel {
        QvmKernel::Standard => ((m, n.div_ceil(bn), b), (32, 2, 1)),
        QvmKernel::SplitK { split_k, .. } => ((m, n / bn, b * split_k), (32, 2, 1)),
    }
}

/// Format the kernel symbol name. Matches the `INST_QVM_*` macros
/// in `shaders/quantized_qvm.metal`.
pub fn qvm_kernel_name(
    kernel: QvmKernel,
    dtype: DequantDtype,
    scale_dtype: ScaleDtype,
    group_size: u32,
    bits: u32,
) -> String {
    let dtype = dtype.symbol_infix();
    let sdt = scale_dtype.symbol_infix();
    match kernel {
        QvmKernel::Standard => {
            format!("affine_qvm_{dtype}_s_{sdt}_gs_{group_size}_b_{bits}_batch_0")
        }
        QvmKernel::SplitK { .. } => {
            format!("affine_qvm_split_k_{dtype}_s_{sdt}_gs_{group_size}_b_{bits}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tape::targets::AppleSiliconGen;

    #[test]
    fn qmv_kernel_pick_follows_mlx_dispatch_qmv() {
        // K==64 + pow2 bits → quad
        assert_eq!(pick_qmv_kernel(2048, 64, 4), QmvKernel::Quad { d: 64 });
        assert_eq!(pick_qmv_kernel(2048, 128, 4), QmvKernel::Quad { d: 128 });
        // K==96 → fast, not quad: a partial block of six lane chunks
        assert_eq!(pick_qmv_kernel(2048, 96, 4), QmvKernel::Fast);
        // bits=3 (not power of 2) at K=64 → not quad
        assert_eq!(pick_qmv_kernel(2048, 64, 3), QmvKernel::Fast);

        // N%8==0 && K%512==0 → fast (Llama-1B q_proj: K=2048, N=2048)
        assert_eq!(pick_qmv_kernel(2048, 2048, 4), QmvKernel::Fast);
        // Llama-1B kv_proj: K=2048, N=512 → fast
        assert_eq!(pick_qmv_kernel(512, 2048, 4), QmvKernel::Fast);
        // Llama-1B gate/up_proj: K=2048, N=8192 → fast
        assert_eq!(pick_qmv_kernel(8192, 2048, 4), QmvKernel::Fast);
        // Llama-1B down_proj: K=8192, N=2048 → fast
        assert_eq!(pick_qmv_kernel(2048, 8192, 4), QmvKernel::Fast);

        // Gemma 4's hidden, dense MLP and expert widths: MLX's generic, our fast
        assert_eq!(pick_qmv_kernel(2048, 2816, 4), QmvKernel::Fast);
        assert_eq!(pick_qmv_kernel(2048, 2112, 4), QmvKernel::Fast);
        assert_eq!(pick_qmv_kernel(2048, 704, 4), QmvKernel::Fast);
        // K%16!=0 → generic
        assert_eq!(pick_qmv_kernel(2048, 1024, 4), QmvKernel::Fast);
        assert_eq!(pick_qmv_kernel(2048, 1023, 4), QmvKernel::Generic);
        assert_eq!(pick_qmv_kernel(2048, 1032, 4), QmvKernel::Generic);
        // N%8!=0 → generic
        assert_eq!(pick_qmv_kernel(2049, 2048, 4), QmvKernel::Generic);
    }

    #[test]
    fn qmv_kernel_pick_splits_the_fast_tile_by_fold() {
        // m≥2 takes the wide band on a gen-15+ (M5) target…
        for m in [2u32, 3, 4, 8] {
            assert!(matches!(
                pick_qmv_kernel_wide(2048, 2048, 4, m, true),
                QmvKernel::Wide { .. }
            ));
            // …and before it, the same buckets decode on the fast kernel's fold
            // twin: MLX's 8-row threadgroups, not the one-row kernel's 4.
            assert_eq!(
                pick_qmv_kernel_wide(2048, 2048, 4, m, false),
                QmvKernel::FastFold
            );
        }
        // One-row buckets keep the one-row kernel at either gate.
        assert_eq!(
            pick_qmv_kernel_wide(2048, 2048, 4, 1, false),
            QmvKernel::Fast
        );
        assert_eq!(
            pick_qmv_kernel_wide(2048, 2048, 4, 1, true),
            QmvKernel::Fast
        );
        // The twin follows fast's coverage rule.
        assert_eq!(
            pick_qmv_kernel_wide(2049, 2048, 4, 4, false),
            QmvKernel::Generic
        );
    }

    #[test]
    fn qmv_kernel_pick_routes_sub_tile_n_to_tiny() {
        // Sub-tile N at one row: ours, not MLX's — `dispatch_qmv` sends the
        // generic kernel here and leaves a whole simdgroup parked (the same
        // class of measured divergence as the NAX floor, #326).
        // Qwen3.6's shared-expert gate: N=1, K=2048, 8-bit.
        assert_eq!(pick_qmv_kernel_wide(1, 2048, 8, 1, false), QmvKernel::Tiny);
        // odd sub-tile N at 4-bit, whole second K pass
        assert_eq!(pick_qmv_kernel_wide(7, 2048, 4, 1, false), QmvKernel::Tiny);
        // partial second pass: K = 1024 + 8 lane chunks
        assert_eq!(pick_qmv_kernel_wide(1, 1152, 4, 1, false), QmvKernel::Tiny);
        // the 3-bit packing's word indexing doesn't divide by lane
        assert_eq!(
            pick_qmv_kernel_wide(1, 2048, 3, 1, false),
            QmvKernel::Generic
        );
        // K must be a whole multiple of the 16-value lane chunk
        assert_eq!(
            pick_qmv_kernel_wide(1, 1023, 4, 1, false),
            QmvKernel::Generic
        );
        // N=8 is fast's whole tile, not sub-tile
        assert_eq!(pick_qmv_kernel_wide(8, 2048, 4, 1, false), QmvKernel::Fast);
        // M ≥ 2 keeps the wide band ahead of tiny
        assert!(matches!(
            pick_qmv_kernel_wide(1, 2048, 8, 2, true),
            QmvKernel::Wide { .. }
        ));
        // quad still wins its K band first
        assert_eq!(
            pick_qmv_kernel_wide(1, 128, 4, 1, false),
            QmvKernel::Quad { d: 128 }
        );

        // One threadgroup per (row, batch): all of N lives in it, both
        // simdgroups splitting K.
        let ((tx, ty, tz), (gx, gy, gz)) = qmv_dispatch_shape(QmvKernel::Tiny, 1, 7, 3);
        assert_eq!((tx, ty, tz), (1, 1, 3));
        assert_eq!((gx, gy, gz), (32, 2, 1));

        // Decoded against the INST_QMV_* rows in shaders/quantized_qmv.metal.
        assert_eq!(
            qmv_kernel_name(
                QmvKernel::Tiny,
                DequantDtype::Bf16,
                ScaleDtype::Bf16,
                64,
                8,
                false
            ),
            "affine_qmv_tiny_bf16_s_bf16_gs_64_b_8_batch_0"
        );
    }

    #[test]
    fn qmv_dispatch_shape_matches_mlx_grid_dims() {
        // qmv_quad: bn = 64
        let ((tx, ty, tz), (gx, gy, gz)) =
            qmv_dispatch_shape(QmvKernel::Quad { d: 64 }, 1, 2048, 1);
        assert_eq!((tx, ty, tz), (1, 2048u32.div_ceil(64), 1));
        assert_eq!((gx, gy, gz), (32, 1, 1));

        // qmv_fast: 4-row threadgroups of 2 simdgroups
        let ((tx, ty, tz), (gx, gy, gz)) = qmv_dispatch_shape(QmvKernel::Fast, 1, 2048, 1);
        assert_eq!((tx, ty, tz), (1, 2048 / 4, 1));
        assert_eq!((gx, gy, gz), (32, 2, 1));

        // its fold twin: MLX's 8-row threadgroups over the same 2 simdgroups
        let ((tx, ty, tz), (gx, gy, gz)) = qmv_dispatch_shape(QmvKernel::FastFold, 4, 2048, 1);
        assert_eq!((tx, ty, tz), (4, 2048 / 8, 1));
        assert_eq!((gx, gy, gz), (32, 2, 1));

        // qmv_generic: bn = 8
        let ((tx, ty, tz), _) = qmv_dispatch_shape(QmvKernel::Generic, 1, 2049, 1);
        assert_eq!((tx, ty, tz), (1, 2049u32.div_ceil(8), 1));
    }

    #[test]
    fn qmv_kernel_name_matches_metallib_symbols() {
        // Decoded against the actual exported symbols in
        // shaders/quantized_qmv.metal's INST_QMV_* macros.
        assert_eq!(
            qmv_kernel_name(
                QmvKernel::Fast,
                DequantDtype::Bf16,
                ScaleDtype::F16,
                64,
                4,
                false
            ),
            "affine_qmv_fast_bf16_s_f16_gs_64_b_4_batch_0"
        );
        assert_eq!(
            qmv_kernel_name(
                QmvKernel::FastFold,
                DequantDtype::Bf16,
                ScaleDtype::F16,
                64,
                4,
                false
            ),
            "affine_qmv_fast_bf16_s_f16_gs_64_b_4_t8_batch_0"
        );
        assert_eq!(
            qmv_kernel_name(
                QmvKernel::Generic,
                DequantDtype::F16,
                ScaleDtype::F16,
                32,
                4,
                true
            ),
            "affine_qmv_f16_s_f16_gs_32_b_4_batch_1"
        );
        assert_eq!(
            qmv_kernel_name(
                QmvKernel::Quad { d: 128 },
                DequantDtype::Bf16,
                ScaleDtype::F16,
                128,
                4,
                false
            ),
            "affine_qmv_quad_bf16_s_f16_gs_128_b_4_d_128_batch_0"
        );
    }

    #[test]
    fn qmm_t_split_k_matches_mlx_heuristic() {
        // Llama-1B prefill q_proj: M=64, N=2048, K=2048, gs=64, B=1.
        // n_tiles = 64, m_tiles = 2 → current_tgs = 128 → target_split_k =
        // 512/128 = 4. K/group_size = 32 → cap 32. K % (4*64) = 0 → 4 stands.
        assert_eq!(pick_qmm_t_split_k(64, 2048, 2048, 64), 4);

        // Llama-1B prefill o_proj: same shape, B=1.
        // Same as above.
        assert_eq!(pick_qmm_t_split_k(64, 2048, 2048, 64), 4);

        // Long-prompt prefill: M=512, N=2048, K=2048, gs=64.
        // n_tiles = 64, m_tiles = 16 → current_tgs = 1024 → target_split_k
        // = 512/1024 = 0, clamped to 1.
        assert_eq!(pick_qmm_t_split_k(512, 2048, 2048, 64), 1);

        // Decode-shape qmm border: M=18, N=8192, K=2048, gs=64.
        // n_tiles = 256, m_tiles = 1 → tgs = 256 → 512/256 = 2. cap = 32.
        // K % (2*64) = 0 → 2 stands.
        assert_eq!(pick_qmm_t_split_k(18, 8192, 2048, 64), 2);
    }

    #[test]
    fn qmm_t_kernel_pick_routes_splitk_only_for_b_eq_1() {
        // B == 1, decent splitk → SplitK. is_nax=false: this test pins the
        // non-NAX SplitK/Standard routing.
        let k = pick_qmm_t_kernel(
            64,
            std::num::NonZeroU32::new(64).expect("rows"),
            2048,
            2048,
            1,
            PackedGroupSize::new(64).unwrap(),
            PackedBits::new(4).unwrap(),
            false,
        );
        assert!(matches!(k, QmmTKernel::SplitK { split_k: 4, .. }));

        // B > 1 → always Standard
        let k = pick_qmm_t_kernel(
            64,
            std::num::NonZeroU32::new(64).expect("rows"),
            2048,
            2048,
            2,
            PackedGroupSize::new(64).unwrap(),
            PackedBits::new(4).unwrap(),
            false,
        );
        assert_eq!(k, QmmTKernel::Standard);

        // B == 1, splitk collapses to 1 → Standard
        let k = pick_qmm_t_kernel(
            512,
            std::num::NonZeroU32::new(512).expect("rows"),
            2048,
            2048,
            1,
            PackedGroupSize::new(64).unwrap(),
            PackedBits::new(4).unwrap(),
            false,
        );
        assert_eq!(k, QmmTKernel::Standard);
    }

    #[test]
    fn qmm_t_kernel_name_matches_metallib_symbols() {
        assert_eq!(
            qmm_t_kernel_name(
                QmmTKernel::Standard,
                DequantDtype::Bf16,
                ScaleDtype::F16,
                64,
                4,
                true
            ),
            "affine_qmm_t_bf16_s_f16_gs_64_b_4_alN_true_batch_0"
        );
        assert_eq!(
            qmm_t_kernel_name(
                QmmTKernel::Standard,
                DequantDtype::F16,
                ScaleDtype::F16,
                32,
                4,
                false
            ),
            "affine_qmm_t_f16_s_f16_gs_32_b_4_alN_false_batch_0"
        );
        assert_eq!(
            qmm_t_kernel_name(
                QmmTKernel::SplitK {
                    split_k: 4,
                    k_partition_size: 512,
                    bits: Int4Bits::of(4),
                },
                DequantDtype::Bf16,
                ScaleDtype::F16,
                128,
                4,
                true
            ),
            "affine_qmm_t_splitk_bf16_s_f16_gs_128_b_4_alN_true"
        );
    }

    #[test]
    fn qmm_t_dispatch_shape_matches_mlx_grid_dims() {
        // Standard: grid (ceil(N/32), ceil(M/32), B); group (32, 2, 2).
        let ((tx, ty, tz), (gx, gy, gz)) = qmm_t_dispatch_shape(QmmTKernel::Standard, 64, 2048, 1);
        assert_eq!((tx, ty, tz), (64, 2, 1));
        assert_eq!((gx, gy, gz), (32, 2, 2));

        // SplitK: grid (n_tiles, m_tiles, split_k); same group.
        let ((tx, ty, tz), (gx, gy, gz)) = qmm_t_dispatch_shape(
            QmmTKernel::SplitK {
                split_k: 4,
                k_partition_size: 512,
                bits: Int4Bits::of(4),
            },
            64,
            2048,
            1,
        );
        assert_eq!((tx, ty, tz), (64, 2, 4));
        assert_eq!((gx, gy, gz), (32, 2, 2));

        // Nax: grid (ceil(N/64), ceil(M/64), B); group (32, wn=2, wm=2) —
        // MLX's 3D threadgroup (see `qmm_nax` in mlx quantized.cpp). Tile
        // mapping is from simdgroup_index, so (32,2,2) is bit-identical to
        // a flat (128,1,1) but ~7% faster on the MPP matmul2d scheduler.
        // The producer schedule adds a fifth simdgroup.
        let shared = QmmTKernel::Nax(NaxDequant::Loader);
        let ((tx, ty, tz), (gx, gy, gz)) = qmm_t_dispatch_shape(shared, 128, 2048, 1);
        assert_eq!((tx, ty, tz), (32, 2, 1));
        assert_eq!((gx, gy, gz), (32, 2, 2));
        let producer = QmmTKernel::Nax(NaxDequant::Producer);
        assert_eq!(
            qmm_t_dispatch_shape(producer, 128, 2048, 1),
            ((32, 2, 1), (32, 5, 1))
        );
    }

    #[test]
    fn nax_dequant_picks_the_producer_only_where_every_cutoff_holds() {
        let rows = |r: u32| std::num::NonZeroU32::new(r).expect("rows");
        let (fewest, n, k) = (
            NaxDequant::PRODUCER_MIN_ROWS,
            64 * NaxDequant::PRODUCER_MIN_N_TILES,
            64 * NaxDequant::PRODUCER_MIN_K_STEPS,
        );
        assert_eq!(
            NaxDequant::for_shape(rows(fewest), n, k),
            NaxDequant::Producer
        );
        assert_eq!(
            NaxDequant::for_shape(rows(fewest - 1), n, k),
            NaxDequant::Loader
        );
        assert_eq!(
            NaxDequant::for_shape(rows(fewest), n - 64, k),
            NaxDequant::Loader
        );
        assert_eq!(
            NaxDequant::for_shape(rows(fewest), n, k - 64),
            NaxDequant::Loader
        );
        assert_eq!(NaxDequant::for_pairs(fewest, n, k), NaxDequant::Producer);
        assert_eq!(NaxDequant::for_pairs(fewest - 1, n, k), NaxDequant::Loader);
        // The 512-row bucket: the producer's where its smallest request is past two tiles.
        let pick = |fewest| {
            pick_qmm_t_kernel(
                512,
                rows(fewest),
                n,
                k,
                1,
                PackedGroupSize::new(64).unwrap(),
                PackedBits::new(4).unwrap(),
                true,
            )
        };
        assert_eq!(pick(fewest), QmmTKernel::Nax(NaxDequant::Producer));
        assert_eq!(pick(65), QmmTKernel::Nax(NaxDequant::Loader));
        // Gemma 4's router (128 outputs) stays on the loader at any length.
        assert_eq!(
            pick_qmm_t_kernel(
                8192,
                std::num::NonZeroU32::new(8192).expect("rows"),
                128,
                2816,
                1,
                PackedGroupSize::new(64).unwrap(),
                PackedBits::new(4).unwrap(),
                true
            ),
            QmmTKernel::Nax(NaxDequant::Loader)
        );
    }

    #[test]
    fn qvm_kernel_pick_matches_mlx_rule() {
        // K < 1024 → Standard
        assert_eq!(pick_qvm_kernel(64), QvmKernel::Standard);
        assert_eq!(pick_qvm_kernel(1023), QvmKernel::Standard);
        // K == 1024 → SplitK with split_k=8
        let k = pick_qvm_kernel(1024);
        assert!(matches!(
            k,
            QvmKernel::SplitK {
                split_k: 8,
                k_partition_size: 128,
                final_block_size: 128,
            }
        ));
        // K = 4096 → SplitK with split_k=8, split_D=512
        let k = pick_qvm_kernel(4096);
        assert!(matches!(
            k,
            QvmKernel::SplitK {
                split_k: 8,
                k_partition_size: 512,
                final_block_size: 512,
            }
        ));
        // K = 8193 → split_k=32 (K > 8192)
        let k = pick_qvm_kernel(8193);
        assert!(matches!(k, QvmKernel::SplitK { split_k: 32, .. }));
        // K = 8200 → split_k=32, split_D=257, final_block_size=200
        // (K - 31*257 = 8200 - 7967 = 233, but 8200/32 ceil = 257)
        let k = pick_qvm_kernel(8200);
        if let QvmKernel::SplitK {
            split_k,
            k_partition_size,
            final_block_size,
        } = k
        {
            assert_eq!(split_k, 32);
            assert_eq!(k_partition_size, 257); // ceil(8200/32)
            assert_eq!(final_block_size, 8200 - 31 * 257);
        } else {
            panic!("expected SplitK, got {k:?}");
        }
    }

    #[test]
    fn qvm_dispatch_shape_matches_mlx() {
        // qvm: grid (M, ceil(N / bn), B); bn = min(gs, 32)*2 = 64
        let ((tx, ty, tz), (gx, gy, gz)) = qvm_dispatch_shape(QvmKernel::Standard, 1, 4096, 1, 64);
        assert_eq!((tx, ty, tz), (1, 4096 / 64, 1));
        assert_eq!((gx, gy, gz), (32, 2, 1));

        // qvm_split_k: grid (M, N/bn, B * split_k)
        let kernel = QvmKernel::SplitK {
            split_k: 8,
            k_partition_size: 512,
            final_block_size: 512,
        };
        let ((tx, ty, tz), _) = qvm_dispatch_shape(kernel, 1, 4096, 1, 64);
        assert_eq!((tx, ty, tz), (1, 4096 / 64, 8));
    }

    #[test]
    fn qvm_kernel_name_matches_metallib_symbols() {
        assert_eq!(
            qvm_kernel_name(
                QvmKernel::Standard,
                DequantDtype::Bf16,
                ScaleDtype::F16,
                64,
                4
            ),
            "affine_qvm_bf16_s_f16_gs_64_b_4_batch_0"
        );
        assert_eq!(
            qvm_kernel_name(
                QvmKernel::SplitK {
                    split_k: 8,
                    k_partition_size: 512,
                    final_block_size: 512
                },
                DequantDtype::F16,
                ScaleDtype::F16,
                128,
                4
            ),
            "affine_qvm_split_k_f16_s_f16_gs_128_b_4"
        );
    }

    #[test]
    fn qmm_n_kernel_name_matches_metallib_symbols() {
        assert_eq!(
            qmm_n_kernel_name(DequantDtype::Bf16, ScaleDtype::F16, 64, 4),
            "affine_qmm_n_bf16_s_f16_gs_64_b_4_batch_0"
        );
        assert_eq!(
            qmm_n_kernel_name(DequantDtype::F16, ScaleDtype::F16, 32, 4),
            "affine_qmm_n_f16_s_f16_gs_32_b_4_batch_0"
        );
    }

    #[test]
    fn qmm_n_dispatch_shape_matches_mlx() {
        // qmm_n: grid (ceil(N/32), ceil(M/32), B); group (32, 2, 2)
        let ((tx, ty, tz), (gx, gy, gz)) = qmm_n_dispatch_shape(64, 2048, 1);
        assert_eq!((tx, ty, tz), (64, 2, 1));
        assert_eq!((gx, gy, gz), (32, 2, 2));
    }

    #[test]
    fn qmv_batch_limit_matches_mlx_table() {
        // M3+ default branch (non-'d'): 18, 12, 10 per (K, N) buckets
        assert_eq!(get_qmv_batch_limit(2048, 2048, AppleSiliconGen::M3), 18);
        assert_eq!(get_qmv_batch_limit(4096, 4096, AppleSiliconGen::M3), 12);
        assert_eq!(get_qmv_batch_limit(8192, 8192, AppleSiliconGen::M3), 10);
        assert_eq!(get_qmv_batch_limit(2048, 2048, AppleSiliconGen::M4), 18);

        // M1/M2 branch: 14, 10, 6
        assert_eq!(get_qmv_batch_limit(2048, 2048, AppleSiliconGen::M1), 14);
        assert_eq!(get_qmv_batch_limit(4096, 4096, AppleSiliconGen::M2), 10);
        assert_eq!(get_qmv_batch_limit(8192, 8192, AppleSiliconGen::M1), 6);
    }
}
