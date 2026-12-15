// SPDX-License-Identifier: Apache-2.0

//! `make_ttir`: THE PASS PIPELINE BETWEEN THE TWO BRIDGES, in Rust, on values.
//!
//! # WHY THIS MODULE HAD TO EXIST BEFORE THE BRIDGES COULD BE WIRED
//!
//! `triton.compile` reaches the form bridge two consumes in TWO steps, not one:
//!
//! ```text
//!   ASTSource.make_ir(...)     code_generator.py walks the AST -> RAW ttir
//!   backend.make_ttir(...)     inliner, canonicalizer, ttir-combine,
//!                              reorder-broadcast, cse, symbol-dce
//! ```
//!
//! [`crate::codegen`] ports the FIRST step, and its oracle is `<name>.ttir_raw.mlir`.
//! `third_party/spyre/backend/compiler.py:115` is the second, and its output
//! (`<name>.ttir.mlir`) is what [`triton_ktir::make_ktir`] was ported against. The gap
//! between them is not cosmetic: **the raw form has EIGHT to TEN `tt.func`s** (every
//! `@triton.jit` helper and every generated `triton.language.standard.*`), and bridge
//! two's `Module::kernel()` refuses anything but exactly one. So "wire bridge one to
//! bridge two as values" is not a plumbing job with a converter in the middle -- the
//! inliner is load-bearing, and without it the value path cannot reach KTIR at all.
//!
//! # WHAT IS PORTED, EACH BECAUSE A GOLDEN DEMANDS IT
//!
//! Not MLIR's canonicalizer. The EFFECTS the pinned pipeline depends on, measured one
//! at a time against `tests/goldens/<name>.ttir.mlir`:
//!
//! 1. [`drop_unreachable_blocks`] -- `handle_returns` leaves a trailing block holding
//!    one `ub.poison` per result plus a second `tt.return`, and every generated helper
//!    has one. MLIR's inliner cannot splice a multi-block callee into the middle of a
//!    block without splitting it; the canonicalizer deletes the block instead, because
//!    it has no predecessors.
//! 2. [`inline_calls`] -- `tt.call` disappears and the callee's body is spliced in with
//!    its arguments substituted. Run to a fixed point: `tl.sum` calls
//!    `_sum_combine`, which is a second level.
//! 3. [`cse`] then [`dce`], to a fixed point -- the duplicate constants each descriptor
//!    materializes, and the whole `extsi`/`cmpi`/`andi` 32-bit-overflow check
//!    `semantic.mul` emits and nothing reads.
//! 4. [`hoist_constants`] -- constants to the top of the function's entry block.
//! 5. [`symbol_dce`] -- the private helpers, once nothing calls them.
//!
//! `ttir-combine` and `reorder-broadcast` are NOT ported whole, and that is a measurement
//! rather than an omission: `tests/make_ttir.rs` diffs every configuration field by field,
//! and the patterns a kernel has needed are ported one by one, each with the kernel that
//! needed it: `ttir-combine`'s [`rank_reduce_descriptor_loads`] and [`combine_add_ptrs`], and
//! `reorder-broadcast`'s unary [`move_broadcast_after_elementwise`].
//!
//! # WHAT THIS DELIBERATELY DOES NOT REPRODUCE, AND WHY IT CANNOT MATTER
//!
//! **LOCATIONS.** MLIR's inliner rewrites every inlined op's location to
//! `callsite(<callee loc> at <caller loc>)`, and its constant folder materializes the
//! hoisted constants afresh with `loc(unknown)` -- measured, in
//! `tests/goldens/rmsnorm.ttir.mlir`, where the seven hoisted constants carry
//! `#loc3 = loc(unknown)` although the raw ones each carried a `NameLoc`.
//! [`crate::ttir::Loc`] has no `CallSite` variant, so the first is not representable
//! here at all.
//!
//! THE REASON THIS IS SOUND, stated so it is checkable rather than asserted: bridge
//! two's IR (`triton_ktir::ir`) HAS NO LOCATION FIELD. Not a dropped one -- there is no
//! place to put one. So a location difference at this stage cannot reach KTIR, the
//! bundle, or the program. `tests/make_ttir.rs` therefore gates on structure and
//! reports location findings SEPARATELY, with their count, so "we ignored the locs"
//! stays a number on the record instead of a silence.

use std::collections::HashMap;

use crate::ttir::{Attr, Block, Func, Module, Op, Region, Type, ValueId, ValueInfo, Visibility};
use crate::{Error, Result};

/// Run the `make_ttir` pipeline, in `make_ttir`'s order, on a ttir value.
///
/// FAIL CLOSED: a construct these passes cannot account for is an [`Error`] naming it,
/// never a partially optimized module. The one that can actually happen is a
/// `tt.call` to a symbol that is not in the module.
pub fn make_ttir(m: &mut Module) -> Result<()> {
    drop_unreachable_blocks(m)?;
    inline_calls(m)?;
    // A fold enables a CSE, a CSE enables a DCE, and a DCE can expose another fold.
    for _ in 0..64 {
        let mut changed = false;
        changed |= fold_identity_casts(m);
        changed |= fold_constant_arith(m);
        changed |= fold_constant_selects(m);
        changed |= fold_int_identities(m);
        changed |= fold_float_identities(m);
        changed |= fold_constant_int_casts(m);
        changed |= fold_constant_int_to_float(m);
        changed |= fold_truncf_of_int_to_float(m);
        changed |= fold_splat_of_constant(m);
        changed |= rank_reduce_descriptor_loads(m);
        changed |= combine_add_ptrs(m);
        changed |= sort_commutative_operands(m);
        changed |= move_broadcast_after_elementwise(m);
        changed |= promote_single_trip_loops(m);
        // DEAD CODE GOES BEFORE CSE, as the C++ pipeline orders them (its canonicalizer, which
        // erases dead ops, runs before `cse`): merging a dead occurrence with a live one first
        // would keep the dead one's position.
        changed |= dce(m);
        changed |= cse(m);
        if !changed {
            break;
        }
    }
    hoist_constants(m);
    // HOISTING EXPOSES DUPLICATES, and it is not a hypothetical: `attention_flash_causal`
    // has two `scf.for` bodies that each fold `qk_scale` into its own
    // `dense<1.44269502> : tensor<64x64xf32>`. Inside the loops those are in different
    // scopes and CSE must not merge them; once both are in the entry block they are one
    // constant, and the golden has one. (`triton_ktir`'s canonicalize records the same
    // ordering requirement for the same reason.)
    while cse(m) | dce(m) {}
    symbol_dce(m);
    Ok(())
}

//===----------------------------------------------------------------------===//
// 3b. Integer identities
//===----------------------------------------------------------------------===//

/// `addi x, 0` / `subi x, 0` / `muli x, 1` / `divsi x, 1` -> `x`, and integer arithmetic
/// on two constants -> a constant.
///
/// MEASURED: `attention_flash`'s `offsetk_y = offset_kv_y + 0` is an `arith.addi` against
/// the zero constant in the raw and is simply absent from the golden -- the loop's
/// `iter_args` take `%offset_kv_y_11` directly. One op, but it sits immediately before the
/// `scf.for`, so without this fold the op sequence diverges at the loop and every finding
/// after it is suppressed.
pub fn fold_int_identities(m: &mut Module) -> bool {
    let ints = int_constants(m);
    let tys: Vec<Type> = m.values.iter().map(|v| v.ty.clone()).collect();
    let mut subst: HashMap<ValueId, ValueId> = HashMap::new();
    let mut changed = false;
    for f in &mut m.funcs {
        for b in &mut f.body.blocks {
            changed |= fold_int_ops(&mut b.ops, &ints, &tys, &mut subst);
        }
    }
    if !subst.is_empty() {
        substitute(m, &subst);
        changed = true;
    }
    changed
}

fn fold_int_ops(
    ops: &mut [Op],
    ints: &HashMap<ValueId, i128>,
    tys: &[Type],
    subst: &mut HashMap<ValueId, ValueId>,
) -> bool {
    let mut changed = false;
    for op in ops.iter_mut() {
        for r in &mut op.regions {
            for b in &mut r.blocks {
                changed |= fold_int_ops(&mut b.ops, ints, tys, subst);
            }
        }
        if op.results.len() != 1 || op.operands.len() != 2 {
            continue;
        }
        let a = op.operands[0];
        let b = op.operands[1];
        let (ka, kb) = (ints.get(&a).copied(), ints.get(&b).copied());

        // Both constant: compute. `divsi`/`remsi` by zero is left alone -- MLIR does not
        // fold it either, because the result is undefined rather than known.
        if let (Some(x), Some(y)) = (ka, kb) {
            let v = match op.name.as_str() {
                "arith.addi" => Some(x + y),
                "arith.subi" => Some(x - y),
                "arith.muli" => Some(x * y),
                "arith.divsi" if y != 0 => Some(x / y),
                "arith.remsi" if y != 0 => Some(x % y),
                _ => None,
            };
            if let Some(v) = v {
                let ty = tys[op.results[0].get() as usize].clone();
                if ty.is_int() && !ty.is_tensor() {
                    op.name = "arith.constant".to_string();
                    op.operands.clear();
                    op.attrs.clear();
                    op.attrs.insert("value".to_string(), Attr::Int(v, ty));
                    changed = true;
                    continue;
                }
            }
        }

        // One side an identity element.
        let keep = match op.name.as_str() {
            "arith.addi" => {
                if kb == Some(0) {
                    Some(a)
                } else if ka == Some(0) {
                    Some(b)
                } else {
                    None
                }
            }
            "arith.subi" if kb == Some(0) => Some(a),
            "arith.muli" => {
                if kb == Some(1) {
                    Some(a)
                } else if ka == Some(1) {
                    Some(b)
                } else {
                    None
                }
            }
            "arith.divsi" if kb == Some(1) => Some(a),
            // `tt.addptr %p, 0` -> `%p` (`AddPtrOp::fold`, upstream `Ops.cpp`): a scalar
            // pointer read at offset 0 -- the first routed pair's expert id -- loads `%p`
            // itself. MEASURED in `expert_slab.ttir.mlir`: the first `tt.load` reads
            // `%desc_ids` directly while every later one reads its own `tt.addptr`.
            "tt.addptr" if kb == Some(0) => Some(a),
            _ => None,
        };
        if let Some(k) = keep {
            subst.insert(op.results[0], k);
        }
    }
    changed
}

//===----------------------------------------------------------------------===//
// 3c. ttir-combine's rank-reducing descriptor load
//===----------------------------------------------------------------------===//

/// `tt.reshape (tt.descriptor_load %d[..])` that only DROPS LEADING UNIT DIMS -> the load,
/// re-typed to the reshape's result (`RankedReduceDescriptorLoads`, upstream
/// `lib/Dialect/Triton/Transforms/Combine.cpp`, one of `ttir-combine`'s patterns).
///
/// The same five conditions as the C++, in its order: the reshape does not allow reorder,
/// its source is a `tt.descriptor_load` with exactly ONE use, the reshape's rank is lower,
/// every dropped leading dim is 1, and the kept trailing dims equal the reshape's shape.
///
/// MEASURED: `expert_slab.ttir.mlir` has NO `tt.reshape` -- each slab load is
/// `!tt.tensordesc<1x64x128xf16> -> tensor<64x128xf16>` directly -- while the raw form
/// reshapes a `tensor<1x64x128xf16>` load. This is the first golden where `ttir-combine`
/// changes anything, which is why the module header's "not ported" measurement held until
/// now.
pub fn rank_reduce_descriptor_loads(m: &mut Module) -> bool {
    let mut uses: HashMap<ValueId, usize> = HashMap::new();
    for f in &m.funcs {
        for b in &f.body.blocks {
            count_uses(&b.ops, &mut uses);
        }
    }
    let mut defs: HashMap<ValueId, (String, Vec<i64>)> = HashMap::new();
    for f in &m.funcs {
        for b in &f.body.blocks {
            collect_load_defs(&b.ops, &m.values, &mut defs);
        }
    }
    let mut retype: HashMap<ValueId, Type> = HashMap::new();
    let mut subst: HashMap<ValueId, ValueId> = HashMap::new();
    for f in &m.funcs {
        for b in &f.body.blocks {
            find_rank_reductions(&b.ops, &m.values, &defs, &uses, &mut retype, &mut subst);
        }
    }
    if subst.is_empty() {
        return false;
    }
    for (v, ty) in retype {
        m.values[v.get() as usize].ty = ty;
    }
    // The reshapes are now unused; `dce` in the same fixed point removes them.
    substitute(m, &subst);
    true
}

//===----------------------------------------------------------------------===//
// 3d. ttir-combine's pointer chain
//===----------------------------------------------------------------------===//

/// `tt.addptr (tt.addptr %p, %a), %b` -> `tt.addptr %p, (arith.addi %a, %b)` —
/// `CombineAddPtrPattern` (upstream `lib/Dialect/Triton/Transforms/Combine.td`), under its
/// constraint `isAddPtrOffsetCombinable` (`Combine.cpp`): the two offsets are one type, and that
/// type is 64 bits wide or both offsets are constants whose sum does not overflow it. The `addi` is
/// left to [`fold_int_identities`], as upstream leaves it to the arith canonicalizer. (Upstream's
/// constant reader also sees through a splat; every chain a kernel here has needed is scalar.)
///
/// MEASURED: `reshape_and_cache_head_major.py`'s under-the-floor write reads
/// `row_index + h * T + t`, which Python groups `(row_index + h * T) + t` — past one token a
/// chain, whose outer pointer the ladder's scalar read cannot trace to its argument ("the slab
/// id's pointer is computed"). At one token `+ 0` folds the chain away (`tt.addptr %p, 0` ->
/// `%p`), which is why a decode step never showed it and a decode batch does.
pub fn combine_add_ptrs(m: &mut Module) -> bool {
    let ints = int_constants(m);
    let mut defs: HashMap<ValueId, (ValueId, ValueId)> = HashMap::new();
    for f in &m.funcs {
        for b in &f.body.blocks {
            collect_add_ptrs(&b.ops, &mut defs);
        }
    }
    let tys: Vec<Type> = m.values.iter().map(|v| v.ty.clone()).collect();
    let mut fresh: Vec<ValueInfo> = Vec::new();
    let base = m.values.len() as u32;
    let mut changed = false;
    for f in &mut m.funcs {
        for b in &mut f.body.blocks {
            changed |= combine_add_ptrs_in(&mut b.ops, &defs, &ints, &tys, base, &mut fresh);
        }
    }
    m.values.extend(fresh);
    changed
}

/// Every `tt.addptr`'s `(ptr, offset)`, by its result.
fn collect_add_ptrs(ops: &[Op], defs: &mut HashMap<ValueId, (ValueId, ValueId)>) {
    for op in ops {
        if op.name == "tt.addptr" && op.operands.len() == 2 && op.results.len() == 1 {
            defs.insert(op.results[0], (op.operands[0], op.operands[1]));
        }
        for r in &op.regions {
            for b in &r.blocks {
                collect_add_ptrs(&b.ops, defs);
            }
        }
    }
}

/// `isAddPtrOffsetCombinable`: one type, and 64 bits wide or two constants whose sum fits it.
fn add_ptr_offsets_combine(
    a: ValueId,
    b: ValueId,
    ints: &HashMap<ValueId, i128>,
    tys: &[Type],
) -> bool {
    let (ta, tb) = (&tys[a.get() as usize], &tys[b.get() as usize]);
    if ta != tb {
        return false;
    }
    let Type::Int(bits, _) = ta.scalar() else {
        return false;
    };
    if *bits == 64 {
        return true;
    }
    match (ints.get(&a), ints.get(&b)) {
        (Some(x), Some(y)) if (1..=64).contains(bits) => {
            let sum = x + y;
            let half = 1i128 << (bits - 1);
            (-half..half).contains(&sum)
        }
        _ => false,
    }
}

fn combine_add_ptrs_in(
    ops: &mut Vec<Op>,
    defs: &HashMap<ValueId, (ValueId, ValueId)>,
    ints: &HashMap<ValueId, i128>,
    tys: &[Type],
    base: u32,
    fresh: &mut Vec<ValueInfo>,
) -> bool {
    let mut changed = false;
    let mut i = 0;
    while i < ops.len() {
        for r in &mut ops[i].regions {
            for b in &mut r.blocks {
                changed |= combine_add_ptrs_in(&mut b.ops, defs, ints, tys, base, fresh);
            }
        }
        let op = &ops[i];
        let chained = (op.name == "tt.addptr" && op.operands.len() == 2)
            .then(|| {
                defs.get(&op.operands[0])
                    .map(|&(p, a)| (p, a, op.operands[1]))
            })
            .flatten()
            .filter(|&(_, a, b)| add_ptr_offsets_combine(a, b, ints, tys));
        if let Some((p, a, b)) = chained {
            let sum = ValueId::new(base + fresh.len() as u32);
            fresh.push(ValueInfo {
                ty: tys[a.get() as usize].clone(),
                loc: op.loc.clone(),
                described: None,
            });
            let mut add = Op::new("arith.addi", op.loc.clone());
            add.operands = vec![a, b];
            add.results = vec![sum];
            ops[i].operands = vec![p, sum];
            ops.insert(i, add);
            changed = true;
            i += 1;
        }
        i += 1;
    }
    changed
}

fn count_uses(ops: &[Op], uses: &mut HashMap<ValueId, usize>) {
    for op in ops {
        for o in &op.operands {
            *uses.entry(*o).or_insert(0) += 1;
        }
        for r in &op.regions {
            for b in &r.blocks {
                count_uses(&b.ops, uses);
            }
        }
    }
}

fn collect_load_defs(
    ops: &[Op],
    values: &[crate::ttir::ValueInfo],
    defs: &mut HashMap<ValueId, (String, Vec<i64>)>,
) {
    for op in ops {
        if op.name == "tt.descriptor_load" && op.results.len() == 1 {
            let r = op.results[0];
            defs.insert(
                r,
                (
                    op.name.clone(),
                    values[r.get() as usize].ty.shape().to_vec(),
                ),
            );
        }
        for r in &op.regions {
            for b in &r.blocks {
                collect_load_defs(&b.ops, values, defs);
            }
        }
    }
}

fn find_rank_reductions(
    ops: &[Op],
    values: &[crate::ttir::ValueInfo],
    defs: &HashMap<ValueId, (String, Vec<i64>)>,
    uses: &HashMap<ValueId, usize>,
    retype: &mut HashMap<ValueId, Type>,
    subst: &mut HashMap<ValueId, ValueId>,
) {
    for op in ops {
        for r in &op.regions {
            for b in &r.blocks {
                find_rank_reductions(&b.ops, values, defs, uses, retype, subst);
            }
        }
        if op.name != "tt.reshape"
            || op.attrs.contains_key("allow_reorder")
            || op.operands.len() != 1
            || op.results.len() != 1
        {
            continue;
        }
        let src = op.operands[0];
        let Some((_, load_shape)) = defs.get(&src) else {
            continue;
        };
        if uses.get(&src).copied() != Some(1) {
            continue;
        }
        let out_ty = &values[op.results[0].get() as usize].ty;
        let out_shape = out_ty.shape();
        if out_shape.len() >= load_shape.len() {
            continue;
        }
        let dropped = load_shape.len() - out_shape.len();
        if load_shape[..dropped].iter().any(|d| *d != 1) || load_shape[dropped..] != *out_shape {
            continue;
        }
        retype.insert(src, out_ty.clone());
        subst.insert(op.results[0], src);
    }
}

//===----------------------------------------------------------------------===//
// 3a. The three folds the goldens demand
//===----------------------------------------------------------------------===//

/// `arith.bitcast %x : T to T` -> `%x`.
///
/// MEASURED: `codegen`'s `scf.for` bounds go through a bitcast that is an IDENTITY when
/// the bound is already i32, which every fixture's is. `arith::BitcastOp::fold` removes
/// it; leaving it in put three extra ops in each SwiGLU configuration (six in the tiled
/// one, which has two loops) and made the op sequence diverge at the loop.
pub fn fold_identity_casts(m: &mut Module) -> bool {
    let tys: Vec<Type> = m.values.iter().map(|v| v.ty.clone()).collect();
    let mut subst: HashMap<ValueId, ValueId> = HashMap::new();
    for f in &m.funcs {
        for b in &f.body.blocks {
            collect_identity_casts(&b.ops, &tys, &mut subst);
        }
    }
    if subst.is_empty() {
        return false;
    }
    substitute(m, &subst);
    // The casts are now unused; `dce` in the same fixed point removes them.
    true
}

/// `arith.extsi` / `arith.extui` / `arith.trunci` of an integer CONSTANT -> the constant
/// re-typed to the cast's result type.
///
/// MEASURED, not invented: MLIR's `IntCastOpInterface`'s folder does exactly this
/// (`CastOp::fold` -- `satisfiesIntegerConstant` re-attributes the value), so upstream
/// `make_ir` output never carries a cast of a constant. It shows up here when a kernel
/// computes a descriptor's STRIDE as a constexpr product (`q_width = NQH * HD` folds to an
/// i32 constant) while `tt.make_tensor_descriptor` takes i64 strides: the frontend's
/// `cast` emits `arith.extsi %q_width : i32 to i64`, and nothing folded it because the
/// sixteen goldens never stated a computed stride.
pub fn fold_constant_int_casts(m: &mut Module) -> bool {
    let ints = int_constants(m);
    if ints.is_empty() {
        return false;
    }
    let tys: Vec<Type> = m.values.iter().map(|v| v.ty.clone()).collect();
    let mut changed = false;
    fn walk(ops: &mut [Op], ints: &HashMap<ValueId, i128>, tys: &[Type], changed: &mut bool) {
        for op in ops.iter_mut() {
            for r in &mut op.regions {
                for b in &mut r.blocks {
                    walk(&mut b.ops, ints, tys, changed);
                }
            }
            if op.results.len() != 1
                || op.operands.len() != 1
                || !matches!(
                    op.name.as_str(),
                    "arith.extsi" | "arith.extui" | "arith.trunci"
                )
            {
                continue;
            }
            let src = op.operands[0];
            let Some(v) = ints.get(&src).copied() else {
                continue;
            };
            let ty = tys[op.results[0].get() as usize].clone();
            if !ty.is_int() || ty.is_tensor() {
                continue;
            }
            op.name = "arith.constant".to_string();
            op.operands.clear();
            op.attrs.clear();
            op.attrs.insert("value".to_string(), Attr::Int(v, ty));
            *changed = true;
        }
    }
    for f in &mut m.funcs {
        for b in &mut f.body.blocks {
            walk(&mut b.ops, &ints, &tys, &mut changed);
        }
    }
    changed
}

/// `arith.sitofp` / `arith.uitofp` of an integer CONSTANT -> the float constant, at the
/// result's own type (`arith::SIToFPOp::fold` / `UIToFPOp::fold`, the canonicalizer's
/// `constFoldCastOp`).
///
/// MEASURED in `moe`: the round-form top-k compares its lane ids against each round's
/// trace-time `j` (`koffs == j`); upstream's `tensor.__eq__` makes `j` an `i32` constant and
/// the promotion casts it, so the raw has a `sitofp` of a constant then a `tt.splat` per
/// round. The golden has neither — eight `dense<j.0> : tensor<8xf16>` constants. Folding the
/// cast here leaves the splat to [`fold_splat_of_constant`], in the same fixed point.
///
/// A SCALAR result only; a tensor `sitofp` of a dense constant is not a form the front end
/// builds (the tensor lanes come from `tt.make_range`, which is not a constant).
pub fn fold_constant_int_to_float(m: &mut Module) -> bool {
    let ints = int_constants(m);
    if ints.is_empty() {
        return false;
    }
    let tys: Vec<Type> = m.values.iter().map(|v| v.ty.clone()).collect();
    let mut changed = false;
    fn walk(ops: &mut [Op], ints: &HashMap<ValueId, i128>, tys: &[Type], changed: &mut bool) {
        for op in ops.iter_mut() {
            for r in &mut op.regions {
                for b in &mut r.blocks {
                    walk(&mut b.ops, ints, tys, changed);
                }
            }
            if op.results.len() != 1
                || op.operands.len() != 1
                || !matches!(op.name.as_str(), "arith.sitofp" | "arith.uitofp")
            {
                continue;
            }
            let Some(v) = ints.get(&op.operands[0]).copied() else {
                continue;
            };
            let ty = tys[op.results[0].get() as usize].clone();
            if !ty.is_floating() || ty.is_tensor() {
                continue;
            }
            op.name = "arith.constant".to_string();
            op.operands.clear();
            op.attrs.clear();
            op.attrs.insert(
                "value".to_string(),
                Attr::Float(crate::ttir::F64Bits::rounded(v as f64, &ty), ty),
            );
            *changed = true;
        }
    }
    for f in &mut m.funcs {
        for b in &mut f.body.blocks {
            walk(&mut b.ops, &ints, &tys, &mut changed);
        }
    }
    changed
}

/// `arith.truncf` of an `arith.sitofp` / `arith.uitofp` -> one `sitofp` / `uitofp` at the
/// `truncf`'s type, when the `truncf` states no rounding mode: MLIR's `TruncFSIToFPToSIToFP` and
/// `TruncFUIToFPToUIToFP` canonicalization patterns (`ArithCanonicalization.td`).
///
/// MEASURED in `moe_persistent_grouped`: the group's lane ids are
/// `tl.arange(0, GROUP)[:, None].to(tl.float32).to(tl.float16)`, which the raw states as a `sitofp`
/// to f32 and a `truncf` to f16, and the golden as one `sitofp` to f16. The `truncf` is rewritten in
/// place, keeping its result value. The cast it read is left to `dce` in the same fixed point when
/// nothing else reads it.
pub fn fold_truncf_of_int_to_float(m: &mut Module) -> bool {
    fn casts(ops: &[Op], out: &mut HashMap<ValueId, (String, ValueId)>) {
        for op in ops {
            if matches!(op.name.as_str(), "arith.sitofp" | "arith.uitofp")
                && op.operands.len() == 1
                && op.results.len() == 1
            {
                out.insert(op.results[0], (op.name.clone(), op.operands[0]));
            }
            for r in &op.regions {
                for b in &r.blocks {
                    casts(&b.ops, out);
                }
            }
        }
    }
    fn walk(ops: &mut [Op], casts: &HashMap<ValueId, (String, ValueId)>, changed: &mut bool) {
        for op in ops.iter_mut() {
            for r in &mut op.regions {
                for b in &mut r.blocks {
                    walk(&mut b.ops, casts, changed);
                }
            }
            if op.name != "arith.truncf"
                || op.operands.len() != 1
                || op.results.len() != 1
                || op.attrs.contains_key("roundingmode")
            {
                continue;
            }
            let Some((name, x)) = casts.get(&op.operands[0]) else {
                continue;
            };
            op.name = name.clone();
            op.operands = vec![*x];
            *changed = true;
        }
    }
    let mut found = HashMap::new();
    for f in &m.funcs {
        for b in &f.body.blocks {
            casts(&b.ops, &mut found);
        }
    }
    if found.is_empty() {
        return false;
    }
    let mut changed = false;
    for f in &mut m.funcs {
        for b in &mut f.body.blocks {
            walk(&mut b.ops, &found, &mut changed);
        }
    }
    changed
}

fn collect_identity_casts(ops: &[Op], tys: &[Type], subst: &mut HashMap<ValueId, ValueId>) {
    for op in ops {
        let identity = matches!(
            op.name.as_str(),
            "arith.bitcast" | "arith.extsi" | "arith.extui" | "arith.trunci"
        ) && op.operands.len() == 1
            && op.results.len() == 1
            && tys[op.operands[0].get() as usize] == tys[op.results[0].get() as usize];
        if identity {
            subst.insert(op.results[0], op.operands[0]);
        }
        for r in &op.regions {
            for b in &r.blocks {
                collect_identity_casts(&b.ops, tys, subst);
            }
        }
    }
}

/// CONSTANT-FOLD float arithmetic whose operands are all constants.
///
/// # WHY THIS IS NOT OPTIONAL, MEASURED IN attention_flash
///
/// `attention_flash.py` initializes `m_i = tl.zeros([BLOCK_M], f16) - float("inf")` and
/// computes `qk_scale = sm_scale * 1.44269504` at f32. In the raw TTIR all four are ops;
/// in `tests/goldens/attention_flash_noncausal.ttir.mlir` they are three CONSTANTS
/// (`dense<0xFC00>` -- an f16 negative infinity -- and the two splats of `1.44269502`),
/// and the scalars that fed them are gone. That is seven ops of difference, and the
/// KTIR-stage passes do not fold floats, so leaving them here carries the difference all
/// the way to the bundle.
///
/// THE ARITHMETIC IS DONE AT THE RESULT'S TYPE, via [`crate::ttir::F64Bits::rounded`].
/// Doing it at f64 and storing the f64 is the trap the golden diff catches immediately:
/// `1.0 * 1.44269504` is `1.44269502` as an f32 and `1.4426950400000001` as a double, and
/// MLIR stores the constant AT ITS TYPE. `1.0/0.0` is left to IEEE, which is what
/// `APFloat` does too, so `0.0 - inf` folds to `-inf` rather than being refused.
///
/// The op is REWRITTEN IN PLACE into an `arith.constant`, keeping its result value, so no
/// operand anywhere needs rewiring. CSE in the same fixed point then merges it with an
/// equal constant and `hoist_constants` lifts it.
pub fn fold_constant_arith(m: &mut Module) -> bool {
    let consts = float_constants(m);
    let tys: Vec<Type> = m.values.iter().map(|v| v.ty.clone()).collect();
    let mut changed = false;
    for f in &mut m.funcs {
        for b in &mut f.body.blocks {
            changed |= fold_arith_ops(&mut b.ops, &consts, &tys);
        }
    }
    changed
}

/// `value -> (the float it is, whether it was a dense splat)`.
fn float_constants(m: &Module) -> HashMap<ValueId, (f64, bool)> {
    fn walk(ops: &[Op], out: &mut HashMap<ValueId, (f64, bool)>) {
        for op in ops {
            if op.name == "arith.constant" && op.results.len() == 1 {
                match op.attrs.get("value") {
                    Some(Attr::Float(b, _)) => {
                        out.insert(op.results[0], (b.get(), false));
                    }
                    Some(Attr::DenseSplat(inner, _)) => {
                        if let Attr::Float(b, _) = &**inner {
                            out.insert(op.results[0], (b.get(), true));
                        }
                    }
                    _ => {}
                }
            }
            for r in &op.regions {
                for b in &r.blocks {
                    walk(&b.ops, out);
                }
            }
        }
    }
    let mut out = HashMap::new();
    for f in &m.funcs {
        for b in &f.body.blocks {
            walk(&b.ops, &mut out);
        }
    }
    out
}

fn fold_arith_ops(ops: &mut [Op], consts: &HashMap<ValueId, (f64, bool)>, tys: &[Type]) -> bool {
    let mut changed = false;
    for op in ops.iter_mut() {
        for r in &mut op.regions {
            for b in &mut r.blocks {
                changed |= fold_arith_ops(&mut b.ops, consts, tys);
            }
        }
        if op.results.len() != 1 {
            continue;
        }
        let args: Option<Vec<f64>> = op
            .operands
            .iter()
            .map(|v| consts.get(v).map(|(f, _)| *f))
            .collect();
        let Some(args) = args else { continue };
        let folded = match (op.name.as_str(), args.len()) {
            ("arith.addf", 2) => Some(args[0] + args[1]),
            ("arith.subf", 2) => Some(args[0] - args[1]),
            ("arith.mulf", 2) => Some(args[0] * args[1]),
            ("arith.divf", 2) => Some(args[0] / args[1]),
            ("arith.negf", 1) => Some(-args[0]),
            // `maxnumf`/`minnumf` are IEEE-754 maxNum/minNum: a NaN operand yields the
            // other one, which `f64::max`/`min` also do.
            ("arith.maxnumf", 2) => Some(args[0].max(args[1])),
            ("arith.minnumf", 2) => Some(args[0].min(args[1])),
            // `maximumf`/`minimumf` are IEEE-754-2019 maximum/minimum: a NaN operand yields
            // NaN, and -0 orders below +0 (`llvm::maximum`, which `MaximumFOp::fold` calls).
            ("arith.maximumf", 2) => Some(ieee_extremum(args[0], args[1], true)),
            ("arith.minimumf", 2) => Some(ieee_extremum(args[0], args[1], false)),
            // A widening is exact -- every value of the narrower type is one of the wider -- so
            // the constant is the operand's, re-typed (`ExtFOp::fold`'s `constFoldCastOp`).
            ("arith.extf", 1) => Some(args[0]),
            // ONLY WHERE THE RESULT IS EXACT. `exp(c)` for a general `c` is a rounded
            // transcendental whose last bit the device's implementation decides, so folding it
            // here would be a different program. The points where the function's value is
            // representable exactly -- and so every implementation must return it -- are folded.
            ("math.exp", 1) | ("math.exp2", 1) => exact_exp(args[0]),
            _ => None,
        };
        let Some(v) = folded else { continue };
        let res_ty = tys[op.results[0].get() as usize].clone();
        if !res_ty.is_floating() {
            continue;
        }
        let elem = res_ty.scalar().clone();
        let inner = Attr::Float(crate::ttir::F64Bits::rounded(v, &elem), elem);
        let attr = if res_ty.is_tensor() {
            Attr::DenseSplat(Box::new(inner), res_ty)
        } else {
            inner
        };
        op.name = "arith.constant".to_string();
        op.operands.clear();
        op.attrs.clear();
        op.attrs.insert("value".to_string(), attr);
        changed = true;
    }
    changed
}

/// `select(cmpf p c1 c2, a, b)` with both compared values constants -> the operand the compare
/// picks: `CmpFOp::fold` makes the compare a constant (`applyCmpPredicate` over its constant
/// operands) and `SelectOp::fold` takes the operand a constant condition picks. The compare,
/// unread then, is dead code.
///
/// MEASURED: `kernels/moe.py`'s first top-k round compares `taken == 0.0` with `taken` the zeros it
/// starts at, and the golden has neither that compare nor the two selects on it.
pub fn fold_constant_selects(m: &mut Module) -> bool {
    let consts = float_constants(m);
    let tys: Vec<Type> = m.values.iter().map(|v| v.ty.clone()).collect();
    fn compares(ops: &[Op], out: &mut HashMap<ValueId, (&'static str, ValueId, ValueId)>) {
        for op in ops {
            if op.name == "arith.cmpf"
                && let ([a, b], [r], Some(Attr::Pred(p))) = (
                    op.operands.as_slice(),
                    op.results.as_slice(),
                    op.attrs.get("predicate"),
                )
            {
                out.insert(*r, (*p, *a, *b));
            }
            for r in &op.regions {
                for b in &r.blocks {
                    compares(&b.ops, out);
                }
            }
        }
    }
    fn selects(ops: &[Op], out: &mut Vec<(ValueId, ValueId, ValueId, ValueId)>) {
        for op in ops {
            if op.name == "arith.select"
                && let ([c, t, f], [r]) = (op.operands.as_slice(), op.results.as_slice())
            {
                out.push((*r, *c, *t, *f));
            }
            for r in &op.regions {
                for b in &r.blocks {
                    selects(&b.ops, out);
                }
            }
        }
    }
    let mut cmps = HashMap::new();
    let mut sels = Vec::new();
    for f in &m.funcs {
        for b in &f.body.blocks {
            compares(&b.ops, &mut cmps);
            selects(&b.ops, &mut sels);
        }
    }
    let mut subst: HashMap<ValueId, ValueId> = HashMap::new();
    for (r, c, t, f) in sels {
        let Some(&(p, a, b)) = cmps.get(&c) else {
            continue;
        };
        let (Some(&(x, _)), Some(&(y, _))) = (consts.get(&a), consts.get(&b)) else {
            continue;
        };
        let Some(holds) = cmp_predicate(p, x, y) else {
            continue;
        };
        let pick = if holds { t } else { f };
        if tys[pick.get() as usize] == tys[r.get() as usize] {
            subst.insert(r, pick);
        }
    }
    if subst.is_empty() {
        return false;
    }
    substitute(m, &subst);
    true
}

/// `arith.cmpf`'s predicate over two values (`applyCmpPredicate`): the ordered predicates are false
/// on a NaN, the unordered ones true.
fn cmp_predicate(p: &str, x: f64, y: f64) -> Option<bool> {
    let unordered = x.is_nan() || y.is_nan();
    Some(match p {
        "false" => false,
        "true" => true,
        "oeq" => !unordered && x == y,
        "ogt" => !unordered && x > y,
        "oge" => !unordered && x >= y,
        "olt" => !unordered && x < y,
        "ole" => !unordered && x <= y,
        "one" => !unordered && x != y,
        "ord" => !unordered,
        "ueq" => unordered || x == y,
        "ugt" => unordered || x > y,
        "uge" => unordered || x >= y,
        "ult" => unordered || x < y,
        "ule" => unordered || x <= y,
        "une" => unordered || x != y,
        "uno" => unordered,
        _ => return None,
    })
}

/// `exp(c)` / `exp2(c)` where the value is exact: `-inf -> +0`, `±0 -> 1`, `+inf -> +inf`,
/// `NaN -> NaN`. Any other `c` is refused (`None`): its result is a rounding.
fn exact_exp(c: f64) -> Option<f64> {
    if c.is_nan() {
        Some(f64::NAN)
    } else if c == f64::NEG_INFINITY {
        Some(0.0)
    } else if c == 0.0 {
        Some(1.0)
    } else if c == f64::INFINITY {
        Some(f64::INFINITY)
    } else {
        None
    }
}

/// IEEE-754-2019 `maximum` (`max = true`) / `minimum`: NaN if either operand is, and a zero
/// pair ordered `-0 < +0`.
fn ieee_extremum(a: f64, b: f64, max: bool) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == 0.0 && b == 0.0 {
        // Equal as numbers, so the answer is decided by the signs alone.
        let negative = if max {
            a.is_sign_negative() && b.is_sign_negative()
        } else {
            a.is_sign_negative() || b.is_sign_negative()
        };
        return if negative { -0.0 } else { 0.0 };
    }
    if max { a.max(b) } else { a.min(b) }
}

//===----------------------------------------------------------------------===//
// 3e. Float identities, over what is known of each value
//===----------------------------------------------------------------------===//

/// What is known of EVERY element a float value can hold: each non-NaN element lies in
/// `[lo, hi]` (a zero of either sign counts as 0 there), `nan` says one may be NaN and
/// `neg_zero` that one may be -0. An empty interval (`lo > hi`) holds only NaNs.
///
/// A FORWARD ANALYSIS OVER OP KINDS, and only the kinds whose result is bounded by IEEE
/// semantics alone ([`float_facts`]). Every other op -- and every block argument, so every
/// loop-carried value -- is [`FloatFacts::UNKNOWN`]. Every bound is a constant of the program,
/// a selection or negation of bounds, or a landmark no rounding can cross (0, 2, f16's largest
/// finite value, an infinity), so no bound depends on how the device rounds.
#[derive(Clone, Copy, Debug, PartialEq)]
struct FloatFacts {
    lo: f64,
    hi: f64,
    nan: bool,
    neg_zero: bool,
}

impl FloatFacts {
    const UNKNOWN: FloatFacts = FloatFacts {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
        nan: true,
        neg_zero: true,
    };

    fn of_constant(c: f64) -> FloatFacts {
        if c.is_nan() {
            FloatFacts {
                lo: f64::INFINITY,
                hi: f64::NEG_INFINITY,
                nan: true,
                neg_zero: false,
            }
        } else {
            FloatFacts {
                lo: c,
                hi: c,
                nan: false,
                neg_zero: c == 0.0 && c.is_sign_negative(),
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.lo > self.hi
    }

    /// No element is NaN or infinite.
    fn finite(&self) -> bool {
        !self.nan && (self.is_empty() || (self.lo.is_finite() && self.hi.is_finite()))
    }

    /// Every element's sign bit is clear: `+0` or above, and never NaN.
    fn sign_clear(&self) -> bool {
        !self.nan && !self.neg_zero && (self.is_empty() || self.lo >= 0.0)
    }

    /// Some element may be `+0` or above zero -- the elements `negf` turns into `-0` or below.
    fn may_hold_zero(&self) -> bool {
        !self.is_empty() && self.lo <= 0.0 && self.hi >= 0.0
    }
}

/// The smallest interval holding every non-empty `[lo, hi]` in `parts`.
fn hull(parts: &[(f64, f64)]) -> (f64, f64) {
    parts
        .iter()
        .filter(|(l, h)| l <= h)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l0, h0), (l, h)| {
            (l0.min(*l), h0.max(*h))
        })
}

/// `maxnumf` (`max = true`) / `minnumf`: IEEE maxNum/minNum, so a NaN operand yields the OTHER
/// operand and the result is NaN only where both are. The result is the extremum of two
/// elements, or one operand's element where the other is NaN.
fn num_extremum(a: FloatFacts, b: FloatFacts, max: bool) -> FloatFacts {
    let pick = |x: f64, y: f64| if max { x.max(y) } else { x.min(y) };
    let mut parts = Vec::with_capacity(3);
    if !a.is_empty() && !b.is_empty() {
        parts.push((pick(a.lo, b.lo), pick(a.hi, b.hi)));
    }
    if a.nan {
        parts.push((b.lo, b.hi));
    }
    if b.nan {
        parts.push((a.lo, a.hi));
    }
    let (lo, hi) = hull(&parts);
    FloatFacts {
        lo,
        hi,
        nan: a.nan && b.nan,
        // Equal zeros may yield either one.
        neg_zero: a.neg_zero || b.neg_zero,
    }
}

/// A `tt.reduce` whose body is ONE binary op of its two block arguments, returned: that op's
/// name. Anything else (several operands, a longer body) is `None`, so its result is unknown.
fn reduce_combiner(op: &Op) -> Option<&str> {
    let [region] = op.regions.as_slice() else {
        return None;
    };
    let [block] = region.blocks.as_slice() else {
        return None;
    };
    let ([a, b], [combine, ret]) = (block.args.as_slice(), block.ops.as_slice()) else {
        return None;
    };
    let args_ok =
        combine.operands.as_slice() == [*a, *b] || combine.operands.as_slice() == [*b, *a];
    let returns = ret.name == "tt.reduce.return" && ret.operands == combine.results;
    (args_ok && returns && combine.results.len() == 1).then_some(combine.name.as_str())
}

/// The result facts of one op, from its operands'. [`FloatFacts::UNKNOWN`] for every op kind
/// not named here.
fn transfer(
    op: &Op,
    facts: &HashMap<ValueId, FloatFacts>,
    consts: &HashMap<ValueId, (f64, bool)>,
    tys: &[Type],
) -> FloatFacts {
    let arg = |i: usize| {
        facts
            .get(&op.operands[i])
            .copied()
            .unwrap_or(FloatFacts::UNKNOWN)
    };
    match (op.name.as_str(), op.operands.len()) {
        ("arith.constant", 0) => consts
            .get(&op.results[0])
            .map(|(c, _)| FloatFacts::of_constant(*c))
            .unwrap_or(FloatFacts::UNKNOWN),
        // Exact (a widening), or a rearrangement of the same elements.
        ("arith.extf", 1)
        | ("tt.splat", 1)
        | ("tt.broadcast", 1)
        | ("tt.expand_dims", 1)
        | ("tt.reshape", 1)
        | ("tt.trans", 1) => arg(0),
        // A narrowing to f16, in WHATEVER rounding mode the device's is: every mode is monotone
        // and keeps the sign (a negative element may land on -0), and none takes a value within
        // f16's range past its largest finite one. So the bounds widen to those landmarks --
        // 0 and ±65504 -- rather than to a rounding of their own, which would be one mode's.
        ("arith.truncf", 1) => {
            const F16_MAX: f64 = 65504.0;
            let a = arg(0);
            if *tys[op.results[0].get() as usize].scalar() != Type::f16() {
                return FloatFacts::UNKNOWN;
            }
            let widen = |v: f64| {
                if v == 0.0 {
                    0.0
                } else if v.abs() <= F16_MAX {
                    F16_MAX.copysign(v)
                } else {
                    f64::INFINITY.copysign(v)
                }
            };
            if a.is_empty() {
                return a;
            }
            FloatFacts {
                lo: if a.lo >= 0.0 { 0.0 } else { widen(a.lo) },
                hi: if a.hi <= 0.0 { 0.0 } else { widen(a.hi) },
                nan: a.nan,
                neg_zero: a.neg_zero || a.lo < 0.0,
            }
        }
        ("arith.negf", 1) => {
            let a = arg(0);
            FloatFacts {
                lo: -a.hi,
                hi: -a.lo,
                nan: a.nan,
                neg_zero: a.may_hold_zero(),
            }
        }
        // `e^x` and `2^x` are positive, so the result is `+0` or above (it underflows to
        // `+0`, never to `-0`). On `x <= 0` the true value is at most 1, so any implementation
        // whose error is under 100% returns below 2: the bound is stated as 2, not 1, because
        // what the folds read is that the result is FINITE, and that must not rest on the
        // implementation's last bit. NaN stays NaN.
        ("math.exp", 1) | ("math.exp2", 1) => {
            let a = arg(0);
            FloatFacts {
                lo: 0.0,
                hi: if a.is_empty() || a.hi <= 0.0 {
                    2.0
                } else {
                    f64::INFINITY
                },
                nan: a.nan,
                neg_zero: false,
            }
        }
        ("arith.maxnumf", 2) => num_extremum(arg(0), arg(1), true),
        ("arith.minnumf", 2) => num_extremum(arg(0), arg(1), false),
        // `tt.dot` is NOT here, deliberately: its accumulation order and width are the
        // implementation's, and a fused multiply-add (or a wide sum narrowed at the end) turns
        // a tiny negative product into -0 even over a +0 accumulator.
        ("tt.reduce", 1) => {
            let a = arg(0);
            match reduce_combiner(op) {
                // Each result is one element of its row, or NaN only where one is.
                Some("arith.maxnumf" | "arith.minnumf" | "arith.maximumf" | "arith.minimumf") => a,
                // A sum of one or more elements, in an order and at a width that are the
                // implementation's: at least the least of them when none is negative, at most
                // the greatest when none is positive. NaN from a NaN element, or from
                // `+inf + -inf` once elements of both signs can overflow. A sum of elements none
                // of which is negative or -0 is never -0; any other sum is allowed to be.
                Some("arith.addf") => FloatFacts {
                    lo: if a.lo >= 0.0 { a.lo } else { f64::NEG_INFINITY },
                    hi: if a.hi <= 0.0 { a.hi } else { f64::INFINITY },
                    nan: a.nan || (a.lo < 0.0 && a.hi > 0.0),
                    neg_zero: a.neg_zero || (!a.is_empty() && a.lo < 0.0),
                },
                _ => FloatFacts::UNKNOWN,
            }
        }
        _ => FloatFacts::UNKNOWN,
    }
}

/// Every float value's [`FloatFacts`], where they are narrower than unknown.
fn float_facts(
    m: &Module,
    consts: &HashMap<ValueId, (f64, bool)>,
    tys: &[Type],
) -> HashMap<ValueId, FloatFacts> {
    // Program order is def-before-use, and a region's ops are walked before the op that owns
    // it -- whose result is defined after its body.
    fn walk(
        ops: &[Op],
        consts: &HashMap<ValueId, (f64, bool)>,
        tys: &[Type],
        out: &mut HashMap<ValueId, FloatFacts>,
    ) {
        for op in ops {
            for r in &op.regions {
                for b in &r.blocks {
                    walk(&b.ops, consts, tys, out);
                }
            }
            let [res] = op.results.as_slice() else {
                continue;
            };
            if !tys[res.get() as usize].is_floating() {
                continue;
            }
            let f = transfer(op, out, consts, tys);
            if f != FloatFacts::UNKNOWN {
                out.insert(*res, f);
            }
        }
    }
    let mut out = HashMap::new();
    for f in &m.funcs {
        for b in &f.body.blocks {
            walk(&b.ops, consts, tys, &mut out);
        }
    }
    out
}

/// What a float identity turns its op into.
enum FloatFold {
    /// The op's result IS this operand.
    Operand(ValueId),
    /// The op's result is a zero of this sign (`true`: `-0`).
    Zero(bool),
}

/// The identity `op(x, c)` satisfies, where `c` is a constant and `c_right` says it is the
/// right operand -- only where it holds for EVERY element `x`'s facts admit.
///
/// Each law is IEEE-754's, for every `x` (NaN and both zeros included) -- `x * 1`, `x / 1`,
/// `x + -0`, `x - +0`, `maxnum(x, NaN)`, `maximum(x, -inf)` -- or holds only on the values
/// the facts admit: `x + +0` changes a `-0` to `+0`, so it needs `x` never `-0`; `x * 0` is
/// the zero itself only for a finite `x` whose sign bit is clear; `maxnum(x, -inf)` is `-inf`
/// at a NaN `x`, so it needs `x` never NaN.
fn float_identity(
    name: &str,
    x: ValueId,
    fx: FloatFacts,
    c: f64,
    c_right: bool,
) -> Option<FloatFold> {
    let zero = c == 0.0;
    let negative = c.is_sign_negative();
    let keep = Some(FloatFold::Operand(x));
    match name {
        // `x + -0 = x` always; `x + +0 = x` except at `x = -0`.
        "arith.addf" if zero && (negative || !fx.neg_zero) => keep,
        // `x - +0 = x` always; `x - -0 = x + +0`.
        "arith.subf" if c_right && zero && (!negative || !fx.neg_zero) => keep,
        "arith.mulf" if c == 1.0 => keep,
        // `x * ±0` is a zero of `0`'s sign for a finite `x` whose sign bit is clear. (A NaN or
        // infinite `x` makes NaN; a `-0` or negative one flips the sign.)
        "arith.mulf" if zero && fx.finite() && fx.sign_clear() => Some(FloatFold::Zero(negative)),
        "arith.divf" if c_right && c == 1.0 => keep,
        // maxNum/minNum drop a NaN operand.
        "arith.maxnumf" | "arith.minnumf" if c.is_nan() => keep,
        "arith.maxnumf" if c == f64::NEG_INFINITY && !fx.nan => keep,
        "arith.minnumf" if c == f64::INFINITY && !fx.nan => keep,
        // maximum/minimum propagate a NaN `x`, and order every other `x` (both zeros too)
        // at or above `-inf` / at or below `+inf`.
        "arith.maximumf" if c == f64::NEG_INFINITY => keep,
        "arith.minimumf" if c == f64::INFINITY => keep,
        _ => None,
    }
}

/// Float identities with one constant operand: `x * 1`, `x / 1`, `x + -0`, `x - +0`,
/// `maximum(x, -inf)` -> `x` always, and -- where [`FloatFacts`] proves IEEE makes them
/// exact -- `x + +0` -> `x`, `x * ±0` -> a zero, `maxnum(x, -inf)` -> `x`.
///
/// A fold whose law does not hold for every value the operand can take is LEFT UNFOLDED, the
/// op lowering as written. The integer forms are [`fold_int_identities`].
///
/// MEASURED: a loop that [`promote_single_trip_loops`] promotes hands its body the carried
/// values' INITIAL constants -- an online softmax's running sum `0` and running maximum `-inf`
/// -- and the carried update `sum * rescale + s` becomes `rescale * 0 + s`: with `rescale` the
/// `exp` of a value at most 0 (so finite and `+0` or above), that is `+0 + s`, and `s` a sum of
/// `exp`s (never -0) is the result. The whole rescale chain is then dead.
pub fn fold_float_identities(m: &mut Module) -> bool {
    let consts = float_constants(m);
    let tys: Vec<Type> = m.values.iter().map(|v| v.ty.clone()).collect();
    let facts = float_facts(m, &consts, &tys);
    let mut subst: HashMap<ValueId, ValueId> = HashMap::new();
    let mut changed = false;
    for f in &mut m.funcs {
        for b in &mut f.body.blocks {
            changed |= fold_float_ops(&mut b.ops, &consts, &facts, &tys, &mut subst);
        }
    }
    if !subst.is_empty() {
        substitute(m, &subst);
        changed = true;
    }
    changed
}

fn fold_float_ops(
    ops: &mut [Op],
    consts: &HashMap<ValueId, (f64, bool)>,
    facts: &HashMap<ValueId, FloatFacts>,
    tys: &[Type],
    subst: &mut HashMap<ValueId, ValueId>,
) -> bool {
    let mut changed = false;
    for op in ops.iter_mut() {
        for r in &mut op.regions {
            for b in &mut r.blocks {
                changed |= fold_float_ops(&mut b.ops, consts, facts, tys, subst);
            }
        }
        let ([a, b], [res]) = (op.operands.as_slice(), op.results.as_slice()) else {
            continue;
        };
        let (a, b, res) = (*a, *b, *res);
        let res_ty = &tys[res.get() as usize];
        if !res_ty.is_floating() {
            continue;
        }
        let facts_of = |v: ValueId| facts.get(&v).copied().unwrap_or(FloatFacts::UNKNOWN);
        // The constant on the right first (where `sort_commutative_operands` puts it), then --
        // for the ops whose operands commute -- on the left.
        let commutes = matches!(
            op.name.as_str(),
            "arith.addf"
                | "arith.mulf"
                | "arith.maxnumf"
                | "arith.minnumf"
                | "arith.maximumf"
                | "arith.minimumf"
        );
        let mut fold = consts
            .get(&b)
            .and_then(|(c, _)| float_identity(&op.name, a, facts_of(a), *c, true));
        if fold.is_none() && commutes {
            fold = consts
                .get(&a)
                .and_then(|(c, _)| float_identity(&op.name, b, facts_of(b), *c, false));
        }
        match fold {
            Some(FloatFold::Operand(x)) if tys[x.get() as usize] == *res_ty => {
                subst.insert(res, x);
            }
            Some(FloatFold::Zero(negative)) => {
                let elem = res_ty.scalar().clone();
                let z = if negative { -0.0 } else { 0.0 };
                let inner = Attr::Float(crate::ttir::F64Bits::new(z), elem);
                let attr = if res_ty.is_tensor() {
                    Attr::DenseSplat(Box::new(inner), res_ty.clone())
                } else {
                    inner
                };
                op.name = "arith.constant".to_string();
                op.operands.clear();
                op.attrs.clear();
                op.attrs.insert("value".to_string(), attr);
                changed = true;
            }
            _ => {}
        }
    }
    changed
}

/// `tt.splat` of a CONSTANT scalar -> a dense splat constant.
///
/// `Semantic::splat` already does this when the constant is known at build time (its
/// header records the measurement). It has to be done again HERE because the constant may
/// only become one after [`fold_constant_arith`]: `attention_flash`'s `qk_scale` is a
/// `mulf` at build time and a constant afterwards, and the golden has its two splats as
/// `dense<1.44269502>` constants with no `tt.splat` left.
pub fn fold_splat_of_constant(m: &mut Module) -> bool {
    let fconsts = float_constants(m);
    let iconsts = int_constants(m);
    let tys: Vec<Type> = m.values.iter().map(|v| v.ty.clone()).collect();
    let mut changed = false;
    for f in &mut m.funcs {
        for b in &mut f.body.blocks {
            changed |= fold_splats(&mut b.ops, &fconsts, &iconsts, &tys);
        }
    }
    changed
}

fn fold_splats(
    ops: &mut [Op],
    fconsts: &HashMap<ValueId, (f64, bool)>,
    iconsts: &HashMap<ValueId, i128>,
    tys: &[Type],
) -> bool {
    let mut changed = false;
    for op in ops.iter_mut() {
        for r in &mut op.regions {
            for b in &mut r.blocks {
                changed |= fold_splats(&mut b.ops, fconsts, iconsts, tys);
            }
        }
        if op.name != "tt.splat" || op.operands.len() != 1 || op.results.len() != 1 {
            continue;
        }
        let res_ty = tys[op.results[0].get() as usize].clone();
        if !res_ty.is_tensor() {
            continue;
        }
        let elem = res_ty.scalar().clone();
        let inner = match (fconsts.get(&op.operands[0]), iconsts.get(&op.operands[0])) {
            // A SCALAR constant only. Splatting an already-dense one is not a form the
            // front end builds, and guessing at it would be a fold with no oracle.
            (Some((v, false)), _) => Attr::Float(crate::ttir::F64Bits::rounded(*v, &elem), elem),
            (None, Some(i)) => Attr::Int(*i, elem),
            _ => continue,
        };
        op.name = "arith.constant".to_string();
        op.operands.clear();
        op.attrs.clear();
        op.attrs.insert(
            "value".to_string(),
            Attr::DenseSplat(Box::new(inner), res_ty),
        );
        changed = true;
    }
    changed
}

/// The unary elementwise ops [`move_broadcast_after_elementwise`] reorders: each computes every
/// element of its result from the same element of its one operand.
const UNARY_ELEMENTWISE: &[&str] = &[
    "arith.extf",
    "arith.truncf",
    "arith.sitofp",
    "arith.uitofp",
    "arith.fptosi",
    "arith.fptoui",
    "arith.extsi",
    "arith.extui",
    "arith.trunci",
];

/// `op(tt.broadcast %x)` -> `tt.broadcast(op %x)`: a unary elementwise op over a broadcast is
/// computed over the broadcast's source and the result broadcast — `reorder-broadcast`'s
/// `MoveBroadcastAfterElementwisePattern` (`lib/Dialect/Triton/Transforms/ReorderBroadcast.cpp`),
/// at its unary form.
///
/// MEASURED: `kernels/moe.py`'s gathered index — `tl.broadcast_to(indices[:, None], ...)
/// .to(tl.float32)` — is `arith.extf` over the `tt.broadcast` in the raw, and the golden casts the
/// `[SLOTS, 1]` column first and broadcasts the cast.
pub fn move_broadcast_after_elementwise(m: &mut Module) -> bool {
    let mut changed = false;
    let mut minted: Vec<ValueInfo> = Vec::new();
    let next = m.values.len() as u32;
    for f in 0..m.funcs.len() {
        let defs = broadcast_sources(&m.funcs[f].body);
        let tys: Vec<Type> = m.values.iter().map(|v| v.ty.clone()).collect();
        for b in &mut m.funcs[f].body.blocks {
            let mut i = 0;
            while i < b.ops.len() {
                let op = &b.ops[i];
                let reorder = UNARY_ELEMENTWISE.contains(&op.name.as_str())
                    && op.operands.len() == 1
                    && op.results.len() == 1
                    && defs.contains_key(&op.operands[0]);
                if !reorder {
                    i += 1;
                    continue;
                }
                let src = defs[&op.operands[0]];
                let res_ty = tys[op.results[0].get() as usize].clone();
                let src_ty = tys[src.get() as usize].clone();
                let narrow = Type::tensor(src_ty.shape(), res_ty.scalar().clone());
                let v = ValueId::new(next + minted.len() as u32);
                minted.push(ValueInfo {
                    ty: narrow,
                    loc: op.loc.clone(),
                    described: None,
                });
                let mut cast = op.clone();
                cast.operands = vec![src];
                cast.results = vec![v];
                let mut bcast = Op::new("tt.broadcast", op.loc.clone());
                bcast.operands = vec![v];
                bcast.results = op.results.clone();
                b.ops[i] = bcast;
                b.ops.insert(i, cast);
                changed = true;
                i += 2;
            }
        }
    }
    m.values.extend(minted);
    changed
}

/// Every `tt.broadcast` result of `r`, by the value it broadcasts.
fn broadcast_sources(r: &Region) -> HashMap<ValueId, ValueId> {
    let mut out = HashMap::new();
    for b in &r.blocks {
        for op in &b.ops {
            if op.name == "tt.broadcast" && op.operands.len() == 1 && op.results.len() == 1 {
                out.insert(op.results[0], op.operands[0]);
            }
            for inner in &op.regions {
                out.extend(broadcast_sources(inner));
            }
        }
    }
    out
}

/// Operations MLIR marks `Commutative`, whose operands its folder therefore reorders.
///
/// `arith.subf`, `arith.divf` and the compares are deliberately absent: reordering those
/// changes the answer.
const COMMUTATIVE: &[&str] = &[
    "arith.addi",
    "arith.addf",
    "arith.muli",
    "arith.mulf",
    "arith.andi",
    "arith.ori",
    "arith.xori",
    "arith.maxnumf",
    "arith.minnumf",
    "arith.maxsi",
    "arith.maxui",
    "arith.minsi",
    "arith.minui",
];

/// Move CONSTANT operands of a commutative op to the right, stably.
///
/// This is `OpTrait::IsCommutative::foldTrait`, and it is not cosmetic: the golden for
/// every SwiGLU configuration has `arith.addf %e_6, %one` where this front end (following
/// `standard.py`'s `1 + tl.exp(-x)`) builds `addf %one, %e`. Operand LINKAGE is what the
/// structural diff compares, so an unsorted commutative op is a reported difference.
pub fn sort_commutative_operands(m: &mut Module) -> bool {
    let consts = constant_values(m);
    let mut changed = false;
    for f in &mut m.funcs {
        for b in &mut f.body.blocks {
            changed |= sort_ops(&mut b.ops, &consts);
        }
    }
    changed
}

fn sort_ops(ops: &mut [Op], consts: &std::collections::HashSet<ValueId>) -> bool {
    let mut changed = false;
    for op in ops.iter_mut() {
        for r in &mut op.regions {
            for b in &mut r.blocks {
                changed |= sort_ops(&mut b.ops, consts);
            }
        }
        if !COMMUTATIVE.contains(&op.name.as_str()) || op.operands.len() < 2 {
            continue;
        }
        let mut sorted: Vec<ValueId> = op
            .operands
            .iter()
            .copied()
            .filter(|v| !consts.contains(v))
            .collect();
        sorted.extend(op.operands.iter().copied().filter(|v| consts.contains(v)));
        if sorted != op.operands {
            op.operands = sorted;
            changed = true;
        }
    }
    changed
}

/// Every value defined by an `arith.constant`, anywhere in the module.
fn constant_values(m: &Module) -> std::collections::HashSet<ValueId> {
    fn walk(ops: &[Op], out: &mut std::collections::HashSet<ValueId>) {
        for op in ops {
            if op.name == "arith.constant" {
                out.extend(op.results.iter().copied());
            }
            for r in &op.regions {
                for b in &r.blocks {
                    walk(&b.ops, out);
                }
            }
        }
    }
    let mut out = std::collections::HashSet::new();
    for f in &m.funcs {
        for b in &f.body.blocks {
            walk(&b.ops, &mut out);
        }
    }
    out
}

/// Replace an `scf.for` whose CONSTANT bounds give a trip count of exactly one with its
/// body.
///
/// This is `scf`'s `SimplifyTrivialLoops`. MEASURED, and it is why two SwiGLU
/// configurations have 35 golden ops and the third has 37: `swiglu_mlp` and
/// `swiglu_mlp_granite` set `BLOCK_K == D_MODEL`, so the K loop runs once and MLIR
/// deletes it; `swiglu_mlp_tiledk` sets `BLOCK_K = 64` against `D_MODEL = 128`, so the
/// loop stays. A port without this pass reports the promoted loop as a missing op and
/// every op after it as a sequence divergence.
///
/// The trip count is MLIR's: `ceil((ub - lb) / step)`, computed only when all three are
/// integer `arith.constant`s. A dynamic bound is left alone.
pub fn promote_single_trip_loops(m: &mut Module) -> bool {
    let mut any = false;
    // One at a time: promoting a loop changes the op indices around it, and the body may
    // itself contain a promotable loop.
    for _ in 0..64 {
        let ints = int_constants(m);
        let Some(site) = find_promotable_for(m, &ints) else {
            return any;
        };
        let loop_op = op_at(m, &site).clone();
        let lb = loop_op.operands[0];
        let inits: Vec<ValueId> = loop_op.operands[3..].to_vec();
        let body = &loop_op.regions[0].blocks[0];

        // iv := lb, carried arg i := init i.
        let mut map: HashMap<ValueId, ValueId> = HashMap::new();
        map.insert(body.args[0], lb);
        for (a, i) in body.args[1..].iter().zip(inits.iter()) {
            map.insert(*a, *i);
        }
        let mut cloned: Vec<Op> = Vec::new();
        let mut yielded: Vec<ValueId> = Vec::new();
        let body_ops = body.ops.clone();
        for op in &body_ops {
            if op.name == "scf.yield" {
                yielded = op
                    .operands
                    .iter()
                    .map(|v| *map.get(v).unwrap_or(v))
                    .collect();
                continue;
            }
            cloned.push(clone_op(m, op, &mut map, &HashMap::new()));
        }
        let ops = ops_at_mut(m, &site);
        ops.splice(site.index..site.index + 1, cloned);
        let mut subst: HashMap<ValueId, ValueId> = HashMap::new();
        for (r, v) in loop_op.results.iter().zip(yielded.iter()) {
            subst.insert(*r, *v);
        }
        substitute(m, &subst);
        any = true;
    }
    any
}

/// `value -> the integer it is`, for every integer `arith.constant`.
fn int_constants(m: &Module) -> HashMap<ValueId, i128> {
    fn walk(ops: &[Op], out: &mut HashMap<ValueId, i128>) {
        for op in ops {
            if op.name == "arith.constant"
                && op.results.len() == 1
                && let Some(Attr::Int(v, _)) = op.attrs.get("value")
            {
                out.insert(op.results[0], *v);
            }
            for r in &op.regions {
                for b in &r.blocks {
                    walk(&b.ops, out);
                }
            }
        }
    }
    let mut out = HashMap::new();
    for f in &m.funcs {
        for b in &f.body.blocks {
            walk(&b.ops, &mut out);
        }
    }
    out
}

fn find_promotable_for(m: &Module, ints: &HashMap<ValueId, i128>) -> Option<Site> {
    for (fi, f) in m.funcs.iter().enumerate() {
        let b = f.body.blocks.first()?;
        if let Some(s) = find_for_in(&b.ops, fi, ints, &mut Vec::new()) {
            return Some(s);
        }
    }
    None
}

fn find_for_in(
    ops: &[Op],
    func: usize,
    ints: &HashMap<ValueId, i128>,
    path: &mut Vec<(usize, usize)>,
) -> Option<Site> {
    for (i, op) in ops.iter().enumerate() {
        // INNERMOST FIRST, so a promoted body cannot be re-scanned with stale indices.
        for (ri, r) in op.regions.iter().enumerate() {
            if let Some(b) = r.blocks.first() {
                path.push((i, ri));
                if let Some(s) = find_for_in(&b.ops, func, ints, path) {
                    return Some(s);
                }
                path.pop();
            }
        }
        if op.name != "scf.for" || op.operands.len() < 3 || op.regions.len() != 1 {
            continue;
        }
        let (Some(lb), Some(ub), Some(st)) = (
            ints.get(&op.operands[0]),
            ints.get(&op.operands[1]),
            ints.get(&op.operands[2]),
        ) else {
            continue;
        };
        if *st <= 0 {
            continue;
        }
        // MLIR's `constantTripCount`: ceil((ub - lb) / step), clamped at zero.
        let span = ub - lb;
        if span <= 0 {
            continue;
        }
        let trips = (span + st - 1) / st;
        if trips == 1 {
            let body = op.regions[0].blocks.first()?;
            if body.args.len() == op.operands.len() - 2 {
                return Some(Site {
                    func,
                    path: path.clone(),
                    index: i,
                });
            }
        }
    }
    None
}

//===----------------------------------------------------------------------===//
// 1. Unreachable blocks
//===----------------------------------------------------------------------===//

/// Delete every block after the first, in every region.
///
/// # This is safe HERE and the check that makes it safe is in the code, not the comment.
///
/// A block after the first is only unreachable if nothing branches to it. In general
/// MLIR that needs a CFG walk; in TTIR as [`crate::codegen`] emits it there are NO
/// branch operations at all -- control flow is `scf.for`'s region and nothing else --
/// so the only way into a later block is to be the entry. The trailing block
/// `handle_returns` creates is exactly the `^bb1: // no predecessors` in every golden.
///
/// So: an op with successors is REFUSED by name rather than assumed absent. If a `cf.br`
/// ever appears, this fails loudly instead of silently deleting reachable code.
pub fn drop_unreachable_blocks(m: &mut Module) -> Result<()> {
    for f in &mut m.funcs {
        drop_in_region(&mut f.body)?;
    }
    Ok(())
}

/// Op names that carry block successors. TTIR from this front end has none; the list
/// exists so that adding one is a refusal instead of a silent miscompile.
const BRANCHING: &[&str] = &["cf.br", "cf.cond_br", "cf.switch", "tt.br"];

fn drop_in_region(r: &mut Region) -> Result<()> {
    for b in &mut r.blocks {
        for op in &mut b.ops {
            if BRANCHING.contains(&op.name.as_str()) {
                return Err(Error::new(
                    format!(
                        "`{}` has block successors, so dropping the later blocks of a region \
                         is not sound. make_ttir's unreachable-block removal is written for \
                         TTIR with no CFG branches (control flow is scf.for's region); a \
                         real CFG needs a reachability walk.",
                        op.name
                    ),
                    0,
                    0,
                ));
            }
            for sub in &mut op.regions {
                drop_in_region(sub)?;
            }
        }
    }
    r.blocks.truncate(1);
    Ok(())
}

//===----------------------------------------------------------------------===//
// 2. The inliner
//===----------------------------------------------------------------------===//

/// Replace every `tt.call` with the callee's body, to a fixed point.
///
/// The callee's values are CLONED into fresh arena slots, because a helper called twice
/// (`triton.language.standard.zeros` is called three times in `attention_flash`) must
/// not share values between the two expansions. The callee's arguments are mapped onto
/// the call's operands, and the call's results are rewritten module-wide to whatever the
/// callee's `tt.return` yielded.
///
/// ⛔ ONE ROUND INLINES EVERY CALL SITE, not one site. The one-site-per-call law this
/// grew from was invisible at fixture scale (every golden's kernel has a handful of
/// sites) and quadratic at kernel scale: `attn_fwd` at the m=96 prefill rung unrolls to
/// ~12,000 `tl.max`/`tl.sum` sites, and a per-site round is a full-module `find_call`
/// scan plus a full-module `substitute` sweep each — minutes of CPU for work one pass
/// does. Batched, a round is ONE scan and ONE sweep, and the rounds that remain count
/// CALL DEPTH (a callee whose own body calls something), which is single digits. The
/// same sites are inlined either way, so the fixed point — and the programs it produces —
/// are identical; only the trajectory changed.
pub fn inline_calls(m: &mut Module) -> Result<()> {
    // Each round strictly shrinks the call graph's edge set (an inlined site is replaced
    // by the callee's body, whose own calls are one level shallower), so the rounds
    // converge unless a cycle can regrow a site: a callee that (transitively) calls
    // itself. That is checked precisely, on the static call graph, rather than by
    // counting rounds.
    while inline_one_round(m)? {
        if calls_cycle(m) {
            return Err(Error::new(
                "make_ttir's inliner cannot reach a fixed point: a @triton.jit function \
                 that (indirectly) calls itself cannot be inlined, and Triton's own \
                 inliner would not terminate on it either",
                0,
                0,
            ));
        }
    }
    Ok(())
}

/// Whether the module's static call graph has a cycle reachable from any call site —
/// the one shape for which call-site inlining has no fixed point.
fn calls_cycle(m: &Module) -> bool {
    use std::collections::{HashMap, HashSet};
    // name -> the callees it names in `tt.call`s (symbol-dce's own collector, nested
    // regions included).
    let mut graph: HashMap<String, HashSet<String>> = HashMap::new();
    for f in &m.funcs {
        let mut callees = HashSet::new();
        for b in &f.body.blocks {
            collect_callees(&b.ops, &mut callees);
        }
        graph.insert(f.name.clone(), callees);
    }
    // Three-colour DFS over the named nodes.
    let mut seen: HashSet<String> = HashSet::new();
    let mut on_stack: HashSet<String> = HashSet::new();
    fn walk(
        name: &str,
        graph: &HashMap<String, HashSet<String>>,
        seen: &mut HashSet<String>,
        on_stack: &mut HashSet<String>,
    ) -> bool {
        if !seen.insert(name.to_string()) {
            // Already fully explored, or currently on the stack.
            return on_stack.contains(name);
        }
        on_stack.insert(name.to_string());
        if let Some(callees) = graph.get(name) {
            for c in callees {
                if walk(c, graph, seen, on_stack) {
                    return true;
                }
            }
        }
        on_stack.remove(name);
        false
    }
    for name in graph.keys().cloned().collect::<Vec<_>>() {
        if walk(&name, &graph, &mut seen, &mut on_stack) {
            return true;
        }
    }
    false
}

/// One round: EVERY call site at the current depth, inlined. `Ok(false)` means there were
/// none left.
///
/// The walk is INDEX-STABLE BY DIRECTION: each block's ops are visited from the END
/// backwards, so splicing a callee body in at index `i` only shifts indices ABOVE `i` --
/// already-visited territory -- and a nested region's sites are visited before their
/// parent op's own index is reached, so a parent splice cannot invalidate an unvisited
/// site's path either. A callee body's own calls (minted by the splice) sit above `i`, so
/// they are skipped this round and picked up by the next -- that is the depth counting.
/// The callee is looked up and cloned BEFORE the ops borrow is taken (`clone_op` mints its
/// fresh values in the ARENA, which is a separate field from `funcs`).
///
/// ONE result-rewrite sweep for the whole round: per-site `substitute` calls are what
/// made this pass quadratic at kernel scale (every sweep is the whole module). The
/// chain-chasing `substitute` resolves same-round sequences, and the backwards walk
/// guarantees a site's operands are already final (SSA: a use follows its definition).
/// Deferring the sweep is sound for every operand that STAYS PUT -- the sweep reaches it
/// wherever it sits -- but not for an operand a later clone COPIES OUT of a callee the
/// round has not yet repaired, which is why the round's map is handed to `expand_call`
/// and composed into every cloned use (see its doc for the case that measured it).
fn inline_one_round(m: &mut Module) -> Result<bool> {
    let mut inlined_any = false;
    let mut subst: HashMap<ValueId, ValueId> = HashMap::new();
    let n_funcs = m.funcs.len();
    for fi in 0..n_funcs {
        let n_blocks = m.funcs[fi].body.blocks.len();
        for bi in 0..n_blocks {
            let n_ops = m.funcs[fi].body.blocks[bi].ops.len();
            let mut i = n_ops;
            while i > 0 {
                i -= 1;
                // Recurse into THIS op's regions first: a region's sites sit below the
                // parent in the splice order, so the parent's own splice (which shifts
                // only indices above it) leaves any unvisited region path intact.
                inline_in_regions(m, fi, bi, &[i], &mut inlined_any, &mut subst)?;
                if m.funcs[fi].body.blocks[bi].ops[i].name != "tt.call" {
                    continue;
                }
                let call = m.funcs[fi].body.blocks[bi].ops[i].clone();
                let (cloned, returned) = expand_call(m, &call, &subst)?;
                for (r, v) in call.results.iter().zip(returned.iter()) {
                    subst.insert(*r, *v);
                }
                let ops = &mut m.funcs[fi].body.blocks[bi].ops;
                ops.splice(i..i + 1, cloned);
                inlined_any = true;
            }
        }
    }
    substitute(m, &subst);
    Ok(inlined_any)
}

/// The `tt.call` sites inside the regions of the op `path` points at (and, nested
/// further, inside THEIR regions) -- the same backwards law, applied depth-first so a
/// parent's splice cannot invalidate an unvisited path. Every access re-borrows through
/// the index chain, so no borrow outlives a splice.
fn inline_in_regions(
    m: &mut Module,
    fi: usize,
    bi: usize,
    path: &[usize],
    inlined_any: &mut bool,
    subst: &mut HashMap<ValueId, ValueId>,
) -> Result<()> {
    let n_regions = op_at_path(m, fi, bi, path).regions.len();
    for ri in 0..n_regions {
        let n_blocks = op_at_path(m, fi, bi, path).regions[ri].blocks.len();
        for bl in 0..n_blocks {
            let n_ops = op_at_path(m, fi, bi, path).regions[ri].blocks[bl].ops.len();
            let mut i = n_ops;
            while i > 0 {
                i -= 1;
                // Regions of the op at THIS index: recurse with the extended path first.
                let mut deeper = path.to_vec();
                deeper.push(i);
                inline_in_regions(m, fi, bi, &deeper, inlined_any, subst)?;
                if op_at_path(m, fi, bi, path).regions[ri].blocks[bl].ops[i].name != "tt.call" {
                    continue;
                }
                let call = op_at_path(m, fi, bi, path).regions[ri].blocks[bl].ops[i].clone();
                let (cloned, returned) = expand_call(m, &call, subst)?;
                for (r, v) in call.results.iter().zip(returned.iter()) {
                    subst.insert(*r, *v);
                }
                let ops = &mut op_at_path_mut(m, fi, bi, path).regions[ri].blocks[bl].ops;
                ops.splice(i..i + 1, cloned);
                *inlined_any = true;
            }
        }
    }
    Ok(())
}

/// The op a `path` of indices points at: `path[0]` into the block's ops, then each later
/// index into the previous op's first region's first block's ops (the frontend's regions
/// hold one block each, so this is a chain, not a search).
fn op_at_path<'m>(m: &'m Module, fi: usize, bi: usize, path: &[usize]) -> &'m Op {
    let mut ops: &'m [Op] = &m.funcs[fi].body.blocks[bi].ops;
    for (n, &i) in path.iter().enumerate() {
        if n + 1 == path.len() {
            return &ops[i];
        }
        ops = &ops[i].regions[0].blocks[0].ops;
    }
    unreachable!("a path is never empty at the call sites")
}

fn op_at_path_mut<'m>(m: &'m mut Module, fi: usize, bi: usize, path: &[usize]) -> &'m mut Op {
    let mut ops: &'m mut [Op] = &mut m.funcs[fi].body.blocks[bi].ops;
    for (n, &i) in path.iter().enumerate() {
        if n + 1 == path.len() {
            return &mut ops[i];
        }
        ops = &mut ops[i].regions[0].blocks[0].ops;
    }
    unreachable!("a path is never empty at the call sites")
}

/// Clone the callee's body under the call's operands, returning the ops to splice and the
/// values the call's results become. The callee is resolved and cloned HERE so no caller
/// holds an ops borrow across the lookup.
///
/// # THE ROUND'S PENDING REWRITES, COMPOSED INTO THE CLONE
///
/// `subst` is the round's deferred result-rewrite map, still unapplied. A CALLEE cloned
/// mid-round can carry operands that map has not repaired yet: round 0 of
/// `attn_fwd_noncausal` (the four-pointer wrapper) splices `_elementwise_max` into
/// `standard.max`'s reduce combiner and then -- still inside the same round -- expands
/// `_attn_fwd_inner`'s call to `standard.max`. The helper's `tt.reduce.return` operand is
/// at that moment the pre-repair id of the spliced call's result, and a clone that maps
/// only fresh-and-argument values copies it VERBATIM. The round-end `substitute` then
/// points every copy at the ORIGINAL helper's replacement -- a value defined in a
/// function the copy is not in. `symbol_dce` removes that function at the end of
/// `make_ttir`, the reference dangles, and bridge two refuses the module as
/// "tt.reduce combiner must be exactly one associative op ...; got 0 ops". The
/// `attn_fwd` entry never hits it (three call levels: its reduce is cloned from the
/// fully-repaired helper in round 1), which is why the goldens stayed green.
///
/// So every value the clone USES is resolved through `subst` FIRST and the clone map
/// SECOND. The order is forced: a pending replacement is always minted by a splice into
/// the SAME function as the value it replaces, so `chase` lands on a value the cloned
/// body itself defines and the clone map then localizes to the copy's own fresh result.
/// The call's OWN operands need no chase -- the backwards walk guarantees they are final
/// (a use's definition is at a lower, not-yet-visited index) -- and the argument map
/// states them as they are.
fn expand_call(
    m: &mut Module,
    call: &Op,
    subst: &HashMap<ValueId, ValueId>,
) -> Result<(Vec<Op>, Vec<ValueId>)> {
    let callee_name = match call.attrs.get("callee") {
        Some(Attr::Str(s)) => s.clone(),
        _ => {
            return Err(Error::new(
                "a tt.call with no `callee` string attribute -- the front end always sets \
                 one, so this is a malformed module rather than an unsupported construct",
                0,
                0,
            ));
        }
    };
    let callee = match m.funcs.iter().find(|f| f.name == callee_name) {
        Some(f) => f.clone(),
        None => {
            return Err(Error::new(
                format!(
                    "tt.call to `@{callee_name}`, which is not in the module -- the inliner \
                     cannot proceed and leaving the call would hand bridge two a symbol it \
                     refuses"
                ),
                0,
                0,
            ));
        }
    };
    let entry = callee
        .body
        .blocks
        .first()
        .ok_or_else(|| Error::new(format!("`@{callee_name}` has an empty body"), 0, 0))?;
    if entry.args.len() != call.operands.len() {
        return Err(Error::new(
            format!(
                "tt.call to `@{callee_name}` passes {} operand(s) but the callee takes {}",
                call.operands.len(),
                entry.args.len()
            ),
            0,
            0,
        ));
    }
    let mut map: HashMap<ValueId, ValueId> = HashMap::new();
    for (a, o) in entry.args.iter().zip(call.operands.iter()) {
        map.insert(*a, *o);
    }
    let mut cloned: Vec<Op> = Vec::new();
    let mut returned: Option<Vec<ValueId>> = None;
    for op in &entry.ops {
        if op.name == "tt.return" {
            // Chased, for the same reason as every cloned operand: a helper's return can
            // name a result the round has not yet repaired.
            returned = Some(
                op.operands
                    .iter()
                    .map(|v| {
                        let resolved = chase(subst, *v);
                        *map.get(&resolved).unwrap_or(&resolved)
                    })
                    .collect(),
            );
            continue;
        }
        cloned.push(clone_op(m, op, &mut map, subst));
    }
    let returned = returned.ok_or_else(|| {
        Error::new(
            format!("`@{callee_name}`'s entry block has no tt.return terminator"),
            0,
            0,
        )
    })?;
    if returned.len() != call.results.len() {
        return Err(Error::new(
            format!(
                "`@{callee_name}` returns {} value(s) but its tt.call has {} result(s)",
                returned.len(),
                call.results.len()
            ),
            0,
            0,
        ));
    }
    Ok((cloned, returned))
}

/// Where a `tt.call` is: the function, the chain of (op index, region index) to get
/// into nested regions, and the index within the innermost block.
#[derive(Clone, Debug)]
struct Site {
    func: usize,
    /// `(op index, region index)` for each level of nesting, outermost first.
    path: Vec<(usize, usize)>,
    index: usize,
}

fn ops_at_mut<'m>(m: &'m mut Module, s: &Site) -> &'m mut Vec<Op> {
    let mut ops = &mut m.funcs[s.func].body.blocks[0].ops;
    for (oi, ri) in &s.path {
        ops = &mut ops[*oi].regions[*ri].blocks[0].ops;
    }
    ops
}

fn op_at<'m>(m: &'m Module, s: &Site) -> &'m Op {
    let mut ops = &m.funcs[s.func].body.blocks[0].ops;
    for (oi, ri) in &s.path {
        ops = &ops[*oi].regions[*ri].blocks[0].ops;
    }
    &ops[s.index]
}

/// Deep-clone `op`, minting a fresh arena value for every value it DEFINES (results and
/// nested block arguments) and mapping every value it USES through `map` -- each use
/// resolved through the round's pending `subst` first, for the reason `expand_call`
/// records: a mid-round callee can still carry pre-repair ids, and the clone map alone
/// has no spelling for them.
fn clone_op(
    m: &mut Module,
    op: &Op,
    map: &mut HashMap<ValueId, ValueId>,
    subst: &HashMap<ValueId, ValueId>,
) -> Op {
    let mut out = Op::new(op.name.clone(), op.loc.clone());
    out.attrs = op.attrs.clone();
    out.operands = op
        .operands
        .iter()
        .map(|v| {
            let resolved = chase(subst, *v);
            *map.get(&resolved).unwrap_or(&resolved)
        })
        .collect();
    for r in &op.results {
        let info = m.values[r.get() as usize].clone();
        let fresh = ValueId::new(m.values.len() as u32);
        m.values.push(info);
        map.insert(*r, fresh);
        out.results.push(fresh);
    }
    for r in &op.regions {
        let mut nr = Region::default();
        for b in &r.blocks {
            let mut nb = Block::default();
            for a in &b.args {
                let info = m.values[a.get() as usize].clone();
                let fresh = ValueId::new(m.values.len() as u32);
                m.values.push(info);
                map.insert(*a, fresh);
                nb.args.push(fresh);
            }
            for inner in &b.ops {
                let c = clone_op(m, inner, map, subst);
                nb.ops.push(c);
            }
            nr.blocks.push(nb);
        }
        out.regions.push(nr);
    }
    out
}

/// Rewrite every operand (and every `tt.return` operand) in the module through `subst`.
fn substitute(m: &mut Module, subst: &HashMap<ValueId, ValueId>) {
    if subst.is_empty() {
        return;
    }
    for f in &mut m.funcs {
        for b in &mut f.body.blocks {
            subst_ops(&mut b.ops, subst);
        }
    }
}

/// Resolve `v` through `subst`, chasing chains: a value replaced by a value that is
/// itself replaced resolves to the end of the chain. A mapping to itself, or a chain
/// longer than 64 (which no round builds -- a splice's replacement is always a fresh
/// value, never itself a key), stops the chase rather than looping.
fn chase(subst: &HashMap<ValueId, ValueId>, v: ValueId) -> ValueId {
    let mut cur = v;
    let mut guard = 0;
    while let Some(next) = subst.get(&cur) {
        if *next == cur || guard > 64 {
            break;
        }
        cur = *next;
        guard += 1;
    }
    cur
}

fn subst_ops(ops: &mut [Op], subst: &HashMap<ValueId, ValueId>) {
    for op in ops {
        for o in &mut op.operands {
            *o = chase(subst, *o);
        }
        for r in &mut op.regions {
            for b in &mut r.blocks {
                subst_ops(&mut b.ops, subst);
            }
        }
    }
}

//===----------------------------------------------------------------------===//
// 3. CSE and DCE
//===----------------------------------------------------------------------===//

/// Operations with NO side effects, so CSE may merge them and DCE may delete them.
///
/// # A LIST, not a predicate on the name's prefix, and the reason is `tt.descriptor_load`.
///
/// `arith.*` and `math.*` are uniformly pure, but `tt.*` is not: `tt.descriptor_load`
/// and `tt.load` READ memory, which makes them neither CSE-able (two loads of the same
/// descriptor at the same offset are not the same value if something wrote between
/// them) nor trivially dead. MLIR's `wouldOpBeTriviallyDead` says the same thing via
/// `MemoryEffectOpInterface`; there is no interface here, so the set is written out.
///
/// Anything NOT in this list is kept and never merged. That is the fail-closed
/// direction: an op wrongly kept shows up as a golden difference, an op wrongly deleted
/// is a silent miscompile.
fn is_pure(op: &Op) -> bool {
    if op.name.starts_with("arith.") || op.name.starts_with("math.") {
        return true;
    }
    matches!(
        op.name.as_str(),
        "tt.splat"
            | "tt.broadcast"
            | "tt.expand_dims"
            | "tt.make_range"
            | "tt.trans"
            // `TT_ReshapeOp : TT_Op<"reshape", [Pure, ...]>` (`TritonOps.td`).
            | "tt.reshape"
            | "tt.addptr"
            | "tt.dot"
            | "tt.get_program_id"
            | "tt.get_num_programs"
            | "tt.make_tensor_descriptor"
            | "tt.reduce"
            | "ub.poison"
            | "tensor.splat"
            | "tensor.empty"
    )
}

/// An operation's memory effect, aggregated over its regions.
///
/// `Read` exists because of `tt.descriptor_load`, whose `desc` operand is declared
/// `Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>]>`
/// (`include/triton/Dialect/Triton/IR/TritonOps.td:1234`). That makes it neither pure nor
/// opaque, and MLIR's CSE treats that middle case specially -- see [`cse`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Eff {
    Pure,
    Read,
    Other,
}

/// Operations that only READ memory.
fn is_read_only(op: &Op) -> bool {
    matches!(
        op.name.as_str(),
        "tt.descriptor_load" | "tt.load" | "tt.descriptor_gather"
    )
}

/// An op's effect, taking the WORST of its own and everything in its regions.
///
/// This models MLIR's `RecursiveMemoryEffects`, which `scf.for` carries: a loop whose body
/// only reads has only a read effect, and that is precisely what lets the second
/// `desc_cos` load in `decoder_two_layers` be CSE'd against the first ACROSS two `scf.for`s.
fn effect(op: &Op) -> Eff {
    // TERMINATORS AND REGION CONTAINERS HAVE NO EFFECT OF THEIR OWN. They are listed
    // separately from `is_pure` because that set means "mergeable and deletable", which a
    // terminator is not. Getting this wrong is not subtle in its consequences and it was
    // measured: with `tt.reduce.return` treated as an unknown writer, every `tt.reduce` in
    // `decoder_two_layers` aggregated to `Eff::Other` and cleared the read map, so the
    // second layer's `desc_cos`/`desc_sin`/`desc_mask` loads did not merge.
    let no_effect_of_its_own = matches!(
        op.name.as_str(),
        "scf.for" | "scf.yield" | "tt.reduce.return" | "linalg.yield" | "tt.return"
    );
    let own = if no_effect_of_its_own || is_pure(op) {
        Eff::Pure
    } else if is_read_only(op) {
        Eff::Read
    } else {
        Eff::Other
    };
    let mut worst = own;
    for r in &op.regions {
        for b in &r.blocks {
            for inner in &b.ops {
                worst = worst.max(effect(inner));
            }
        }
    }
    worst
}

/// Common subexpression elimination, dominance-scoped, with MLIR's read-only rule.
///
/// # PURE OPS: the scope stack is the dominance check
///
/// An op inside an `scf.for` body may reuse a definition from the enclosing block (that
/// definition dominates it), but an op in the enclosing block must NOT reuse one from
/// inside the loop. Entering a region pushes a scope; leaving pops it.
///
/// # READ-ONLY OPS: same block, and no writer in between
///
/// `mlir/lib/Transforms/CSE.cpp` does not stop at memory-effect-free ops. It has an
/// explicit arm for an op with `onlyHasEffect<MemoryEffects::Read>()`, which is merged
/// against an earlier one when `existing->getBlock() == op->getBlock()` and
/// `!hasOtherSideEffectingOpInBetween(existing, op)`.
///
/// THIS IS NOT AN OPTIMIZATION WE CHOSE, IT IS A DIFFERENCE THE GOLDEN FORCED.
/// `decoder_two_layers` calls one block function twice, so after inlining both layers'
/// RoPE loads `desc_cos[0, 0]` and `desc_sin[0, 0]`, and both attention stages load
/// `desc_mask[0, 0]`. The golden has ONE of each. Without this arm ours has six loads
/// where the golden has three, and the op sequence diverges 165 ops in.
///
/// The two conditions are modelled exactly: reuse is looked up in the CURRENT scope only
/// (same block), and the read map is CLEARED by any op whose [`effect`] is [`Eff::Other`]
/// (the single `tt.descriptor_store` at the end of every kernel, and anything containing
/// one).
///
/// A region-carrying op is never itself merged. Two `tt.reduce`s with identical bodies are
/// equal in MLIR's eyes, but proving it needs a structural region comparison and no
/// fixture has two.
pub fn cse(m: &mut Module) -> bool {
    let mut subst: HashMap<ValueId, ValueId> = HashMap::new();
    for f in &mut m.funcs {
        for b in &mut f.body.blocks {
            let mut scopes: Vec<Scope> = vec![Scope::default()];
            cse_ops(&mut b.ops, &mut scopes, &mut subst, &m.values);
        }
    }
    if subst.is_empty() {
        return false;
    }
    substitute(m, &subst);
    true
}

/// One block's worth of CSE state. `pure` is visible to nested scopes; `read` is not, and
/// is cleared by a writer.
#[derive(Default)]
struct Scope {
    pure: HashMap<String, Vec<ValueId>>,
    read: HashMap<String, Vec<ValueId>>,
}

fn cse_ops(
    ops: &mut Vec<Op>,
    scopes: &mut Vec<Scope>,
    subst: &mut HashMap<ValueId, ValueId>,
    values: &[crate::ttir::ValueInfo],
) {
    let mut keep: Vec<Op> = Vec::with_capacity(ops.len());
    for mut op in ops.drain(..) {
        // Operands may already have been rewritten by an earlier merge in this pass.
        for o in &mut op.operands {
            if let Some(r) = subst.get(o) {
                *o = *r;
            }
        }
        if effect(&op) == Eff::Other {
            // A writer: nothing read before it may be reused after it.
            scopes
                .last_mut()
                .expect("a scope is always open")
                .read
                .clear();
        }
        if !op.regions.is_empty() {
            scopes.push(Scope::default());
            for r in &mut op.regions {
                for b in &mut r.blocks {
                    cse_ops(&mut b.ops, scopes, subst, values);
                }
            }
            scopes.pop();
            keep.push(op);
            continue;
        }
        if op.results.is_empty() {
            keep.push(op);
            continue;
        }
        let read_only = is_read_only(&op);
        if !is_pure(&op) && !read_only {
            keep.push(op);
            continue;
        }
        let key = cse_key(&op, values);
        let existing = if read_only {
            // SAME BLOCK ONLY -- an enclosing block's load does not dominate in MLIR's
            // read-only arm, which compares `getBlock()` directly.
            scopes.last().and_then(|s| s.read.get(&key)).cloned()
        } else {
            scopes.iter().rev().find_map(|s| s.pure.get(&key)).cloned()
        };
        match existing {
            Some(prev) => {
                for (r, p) in op.results.iter().zip(prev.iter()) {
                    subst.insert(*r, *p);
                }
            }
            None => {
                let last = scopes.last_mut().expect("a scope is always open");
                let slot = if read_only {
                    &mut last.read
                } else {
                    &mut last.pure
                };
                slot.insert(key, op.results.clone());
                keep.push(op);
            }
        }
    }
    *ops = keep;
}

/// The identity of a pure op: name, operands, attributes, result types.
///
/// Result types are IN the key because `arith.constant 1 : i64` and
/// `arith.constant 1 : i32` differ only there, and merging them would retype a value.
fn cse_key(op: &Op, values: &[crate::ttir::ValueInfo]) -> String {
    let mut s = String::new();
    s.push_str(&op.name);
    s.push('(');
    for o in &op.operands {
        s.push_str(&format!("%{},", o.get()));
    }
    s.push_str(") {");
    for (k, v) in &op.attrs {
        s.push_str(&format!("{k}={},", attr_key(v)));
    }
    s.push_str("} -> ");
    for r in &op.results {
        s.push_str(&format!("{},", values[r.get() as usize].ty));
    }
    s
}

fn attr_key(a: &Attr) -> String {
    match a {
        Attr::Int(v, t) => format!("i{v}:{t}"),
        Attr::Float(b, t) => format!("f{:#x}:{t}", b.bits()),
        Attr::DenseSplat(inner, t) => format!("dense<{}>:{t}", attr_key(inner)),
        Attr::Bool(b) => format!("b{b}"),
        Attr::Str(s) => format!("s{s:?}"),
        Attr::Unit => "unit".to_string(),
        Attr::Pred(p) => format!("p{p}"),
        Attr::Axis(x) => format!("ax{x}"),
        Attr::Array(items) => {
            let inner: Vec<String> = items.iter().map(attr_key).collect();
            format!("[{}]", inner.join(","))
        }
        Attr::Type(t) => format!("t{t}"),
    }
}

/// Delete pure ops whose results nothing reads, to a fixed point.
///
/// Liveness walks INTO regions: a value used only inside an `scf.for` body is LIVE.
/// (`triton-ktir`'s port of the same idea records that treating it as dead drops every
/// attention bundle's key pointer.)
pub fn dce(m: &mut Module) -> bool {
    let mut any = false;
    loop {
        let mut used: std::collections::HashSet<ValueId> = std::collections::HashSet::new();
        for f in &m.funcs {
            for b in &f.body.blocks {
                collect_used(&b.ops, &mut used);
            }
        }
        let mut changed = false;
        for f in &mut m.funcs {
            for b in &mut f.body.blocks {
                changed |= dce_ops(&mut b.ops, &used);
            }
        }
        any |= changed;
        if !changed {
            return any;
        }
    }
}

fn collect_used(ops: &[Op], used: &mut std::collections::HashSet<ValueId>) {
    for op in ops {
        for o in &op.operands {
            used.insert(*o);
        }
        for r in &op.regions {
            for b in &r.blocks {
                collect_used(&b.ops, used);
            }
        }
    }
}

fn dce_ops(ops: &mut Vec<Op>, used: &std::collections::HashSet<ValueId>) -> bool {
    let mut changed = false;
    for op in ops.iter_mut() {
        for r in &mut op.regions {
            for b in &mut r.blocks {
                changed |= dce_ops(&mut b.ops, used);
            }
        }
    }
    let before = ops.len();
    ops.retain(|op| {
        if !is_pure(op) || op.results.is_empty() {
            return true;
        }
        // A region-carrying pure op is dead only if it is pure THROUGHOUT; `tt.reduce`
        // over a pure body is, and that is the only one here.
        op.results.iter().any(|r| used.contains(r))
    });
    changed || ops.len() != before
}

//===----------------------------------------------------------------------===//
// 4. Constant hoisting
//===----------------------------------------------------------------------===//

/// Move every `arith.constant` to the top of its function's ENTRY block.
///
/// Out of `scf.for` bodies too: MLIR's `OperationFolder` hoists into the nearest
/// region that is isolated from above, which for TTIR is the `tt.func` body -- a loop
/// region is not. Safe unconditionally because a constant has no operands, so nothing
/// it depends on can be left behind.
///
/// # THE ORDER IS A REVERSAL, AND IT IS DERIVED FROM MLIR'S RULE RATHER THAN FITTED
///
/// `OperationFolder::insertKnownConstant` moves each constant it meets to the block
/// FRONT -- except when the constant is already at the front, or the op before it is
/// another constant the folder already placed. Walking in program order under that rule
/// makes the hoisted run come out REVERSED, with any run of constants that was ALREADY
/// leading left in its original order behind them:
///
/// ```text
///   [C1, C2, X, C3, C4]   ->   [C4, C3, C1, C2, X]
/// ```
///
/// MEASURED, in `tests/goldens/vector_add.ttir.mlir` (two survivors, `64 : i32` first in
/// the raw and `1 : i64` second, printed `c1_i64` then `c64_i32`) and in
/// `rmsnorm.ttir.mlir` (seven survivors, the two dense splats last in the raw and first
/// in the post). Reproducing it is what lets the op SEQUENCE be compared in order, which
/// is a strictly stronger check than the multiset comparison
/// `triton_ktir::text::diff` falls back on at the next stage.
pub fn hoist_constants(m: &mut Module) {
    for f in &mut m.funcs {
        let Some(entry) = f.body.blocks.first_mut() else {
            continue;
        };
        // The run of constants ALREADY at the front keeps its order and stays behind the
        // moved ones.
        let leading = entry
            .ops
            .iter()
            .take_while(|o| o.name == "arith.constant" && o.regions.is_empty())
            .count();
        let mut tail: Vec<Op> = entry.ops.split_off(leading);
        let head: Vec<Op> = std::mem::take(&mut entry.ops);
        let mut moved: Vec<Op> = Vec::new();
        take_constants(&mut tail, &mut moved);
        moved.reverse();
        entry.ops = moved;
        entry.ops.extend(head);
        entry.ops.extend(tail);
    }
}

fn take_constants(ops: &mut Vec<Op>, out: &mut Vec<Op>) {
    let mut keep: Vec<Op> = Vec::with_capacity(ops.len());
    for mut op in ops.drain(..) {
        for r in &mut op.regions {
            for b in &mut r.blocks {
                take_constants(&mut b.ops, out);
            }
        }
        if op.name == "arith.constant" && op.regions.is_empty() {
            out.push(op);
        } else {
            keep.push(op);
        }
    }
    *ops = keep;
}

//===----------------------------------------------------------------------===//
// 5. symbol-dce
//===----------------------------------------------------------------------===//

/// Delete private functions nothing calls, to a fixed point.
///
/// Public functions are roots: they are the kernel, reachable from outside the module.
pub fn symbol_dce(m: &mut Module) {
    loop {
        let mut called: std::collections::HashSet<String> = std::collections::HashSet::new();
        for f in &m.funcs {
            for b in &f.body.blocks {
                collect_callees(&b.ops, &mut called);
            }
        }
        let before = m.funcs.len();
        m.funcs
            .retain(|f| f.visibility == Visibility::Public || called.contains(&f.name));
        if m.funcs.len() == before {
            return;
        }
    }
}

fn collect_callees(ops: &[Op], out: &mut std::collections::HashSet<String>) {
    for op in ops {
        if op.name == "tt.call"
            && let Some(Attr::Str(s)) = op.attrs.get("callee")
        {
            out.insert(s.clone());
        }
        for r in &op.regions {
            for b in &r.blocks {
                collect_callees(&b.ops, out);
            }
        }
    }
}

//===----------------------------------------------------------------------===//
// Reporting
//===----------------------------------------------------------------------===//

/// What the pipeline did, so a test can assert on it rather than on a printed module.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub funcs_before: usize,
    pub funcs_after: usize,
    pub ops_before: usize,
    pub ops_after: usize,
    pub calls_before: usize,
    pub calls_after: usize,
}

/// Count ops (regions included) and `tt.call`s across every function.
pub fn measure(m: &Module) -> (usize, usize) {
    fn walk(ops: &[Op], n: &mut usize, calls: &mut usize) {
        for op in ops {
            *n += 1;
            if op.name == "tt.call" {
                *calls += 1;
            }
            for r in &op.regions {
                for b in &r.blocks {
                    walk(&b.ops, n, calls);
                }
            }
        }
    }
    let mut n = 0;
    let mut calls = 0;
    for f in &m.funcs {
        for b in &f.body.blocks {
            walk(&b.ops, &mut n, &mut calls);
        }
    }
    (n, calls)
}

/// [`make_ttir`], with a before/after census. The census is the check: `calls_after`
/// must be zero and `funcs_after` must be one, and a test asserts both.
pub fn make_ttir_measured(m: &mut Module) -> Result<Stats> {
    let (ops_before, calls_before) = measure(m);
    let funcs_before = m.funcs.len();
    make_ttir(m)?;
    let (ops_after, calls_after) = measure(m);
    Ok(Stats {
        funcs_before,
        funcs_after: m.funcs.len(),
        ops_before,
        ops_after,
        calls_before,
        calls_after,
    })
}

// Keep the unused-import warnings honest: these are part of the module's vocabulary
// even where only some passes name them.
const _: Option<fn(&Func, &Type)> = None;
