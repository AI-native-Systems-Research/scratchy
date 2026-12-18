//! A fused row program, emitted once as Triton TTIR.
//!
//! A row program ([`RowFold`]) is a group of row-wise steps a target runs as one command. Its
//! region is formed here, once for every target ([`of_row_program`]), and spelled as one
//! `tt.func` by Triton's own builder ([`region_kernel`], driving
//! [`scratchy_ttir::semantic::Semantic`]). A target with a Triton path lowers that module further;
//! a target with none translates it op by op into its own program words. Neither restates what a
//! step computes.
//!
//! # Formation
//!
//! Members in tape order, the driver last. A member's operand is a member's output when an
//! earlier member produces it, else a row the region loads: loads of one target key (the place
//! the target reads the row from, [`RowSource::Key`]) are one load, in first-read order. A member
//! is written when it drives the region or the folds made it an epilogue, every store after the
//! last member. Every read, weight and write is the target's call, made once per occurrence in
//! program order (operand 0 then 1, then the member's weight; the stores last), so a target that
//! records each one records them as it always has.
//!
//! # Emission
//!
//! One row block `[1, cols]` at row `program_id(0)`: the grid is the rows. Each load is emitted
//! just before its first use, a gain just before its norm, the stores after the last member. A
//! descriptor's shape is the region's extents, `described` by the constexpr parameters of
//! [`RegionSig`], which a target lowering the module further binds by position.

use scratchy_ttir::op::TtOp;
use scratchy_ttir::semantic::{Semantic, Val};
use scratchy_ttir::{
    self as tt, Ext, FloatKind, Func, Loc, Module, Op, ParamIx, Rules, Shape, Type, ValueId,
    Visibility,
};

use crate::subtile_ir::{EwKind, GainConvention, SubOp, TensorShape};
use crate::subtile_tape::SlotId;
use crate::tape_folding::{ROW_PROGRAM_STEPS, RowFold, StepRole, TapeFolds};
use crate::tape_steps::OperandIx;

/// The name of a region's kernel in its module.
pub const REGION_FUNC: &str = "region";

/// A library function a region calls: declared in the region's module with no body, which a
/// target either runs natively (its ABI keys on the callee) or gives a body and inlines.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LibFn {
    /// `rms_norm(x, gain, eps, offset)`: `x̂ · (gain + offset)`, `x̂` the row over its RMS.
    RmsNorm,
}

impl LibFn {
    pub const ALL: &[LibFn] = &[LibFn::RmsNorm];

    /// The function's name, the `callee` of its `tt.call`.
    pub const fn name(self) -> &'static str {
        match self {
            LibFn::RmsNorm => "rms_norm",
        }
    }

    /// The function a `tt.call` op calls, when it calls one of these.
    pub fn of(op: &Op) -> Option<LibFn> {
        let callee = match op.attrs.get("callee") {
            Some(tt::Attr::Str(callee)) => callee,
            _ => return None,
        };
        Self::ALL.iter().copied().find(|f| f.name() == callee)
    }
}

/// What a region member computes: one per row-wise [`SubOp`] a region holds ([`RegionOp::of`]).
#[derive(Clone, Copy, Debug)]
pub enum RegionOp {
    Add,
    RmsNorm { eps: f32, gain: GainConvention },
    ScalarWeightMul,
    ScalarMul { scale: f32 },
}

impl RegionOp {
    /// The region op `op` is, when it is one.
    pub fn of(op: &SubOp) -> Option<RegionOp> {
        Some(match *op {
            SubOp::Elementwise(EwKind::Add) => RegionOp::Add,
            SubOp::RmsNorm { eps, gain } => RegionOp::RmsNorm { eps, gain },
            SubOp::ScalarWeightMul => RegionOp::ScalarWeightMul,
            SubOp::ScalarMul { scale } => RegionOp::ScalarMul { scale },
            _ => return None,
        })
    }

    /// The activation operands it reads: an add's two, every other op's first.
    fn arity(self) -> usize {
        match self {
            RegionOp::Add => 2,
            _ => 1,
        }
    }

    /// The weight it reads beside its activations: a norm's gain row, a scalar weight.
    fn weight(self) -> Option<ParamRole> {
        match self {
            RegionOp::RmsNorm { .. } => Some(ParamRole::Gain),
            RegionOp::ScalarWeightMul => Some(ParamRole::Scalar),
            RegionOp::Add | RegionOp::ScalarMul { .. } => None,
        }
    }
}

/// What a region's pointer parameter points at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ParamRole {
    /// A row the region loads.
    Input,
    /// A norm's gain row.
    Gain,
    /// A scalar weight.
    Scalar,
    /// A row the region stores.
    Output,
}

/// A pointer parameter: its role, and its index among that role's, in the order the region
/// first reads (or writes) each.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RegionParam {
    role: ParamRole,
    ix: u8,
}

impl RegionParam {
    pub const fn role(self) -> ParamRole {
        self.role
    }
}

/// The parameter's index among its role's.
impl From<RegionParam> for u8 {
    fn from(p: RegionParam) -> u8 {
        p.ix
    }
}

/// One parameter of a region's kernel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SigParam {
    /// A `tt.func` argument.
    Ptr(RegionParam),
    /// The rows, a constexpr.
    Rows,
    /// The columns, a constexpr.
    Cols,
}

/// A region kernel's parameters, in signature order: its inputs, gains, scalar weights and
/// outputs, each a `tt.func` argument in that order, then its rows and columns as constexprs.
/// A descriptor's `described` shape resolves each extent to the [`ParamIx`] it holds here.
#[derive(Clone, Debug)]
pub struct RegionSig {
    params: Vec<SigParam>,
}

impl RegionSig {
    fn of<K, W>(r: &Region<K, W>) -> RegionSig {
        let role =
            |role, n: usize| (0..n).map(move |i| SigParam::Ptr(RegionParam { role, ix: i as u8 }));
        let params = role(ParamRole::Input, r.inputs.len())
            .chain(role(ParamRole::Gain, r.gains.len()))
            .chain(role(ParamRole::Scalar, r.scalars.len()))
            .chain(role(ParamRole::Output, r.outputs.len()))
            .chain([SigParam::Rows, SigParam::Cols])
            .collect();
        RegionSig { params }
    }

    /// The pointer parameters, in `tt.func` argument order.
    pub fn ptrs(&self) -> impl Iterator<Item = RegionParam> + '_ {
        self.params.iter().filter_map(|p| match *p {
            SigParam::Ptr(p) => Some(p),
            SigParam::Rows | SigParam::Cols => None,
        })
    }

    /// The position `p` holds in the signature.
    pub fn ix(&self, p: SigParam) -> Option<ParamIx> {
        let at = self.params.iter().position(|q| *q == p)?;
        Some(ParamIx(at as u32))
    }
}

/// Why a region cannot be formed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RegionGap {
    /// A member whose op no [`RegionOp`] computes.
    NotARegionOp,
    /// More distinct parameters of a role than the target's [`RowFold`] holds.
    TooMany(ParamRole),
}

/// What a target reads a region off: its steps' ops and operands, and its own record of each
/// read, weight and write. [`of_row_program`] calls each once per occurrence, in program order.
pub trait RowSource {
    /// Where a row lives: two reads of one key are one load.
    type Key: Copy + PartialEq;
    /// What a weight parameter binds.
    type Weight: Copy;
    type Error;
    /// The op step `s` computes.
    fn op(&self, s: SlotId) -> Result<&SubOp, Self::Error>;
    /// The step whose output operand `k` of `s` is, when a step's.
    fn producer(&self, s: SlotId, k: OperandIx) -> Result<Option<SlotId>, Self::Error>;
    /// Where operand `k` of `s` is read from.
    fn read(&mut self, s: SlotId, k: OperandIx) -> Result<Self::Key, Self::Error>;
    /// The weight `s` reads in `role`.
    fn weight(&mut self, s: SlotId, role: ParamRole) -> Result<Self::Weight, Self::Error>;
    /// Where `s`'s output is stored.
    fn write(&mut self, s: SlotId) -> Result<Self::Key, Self::Error>;
    /// The target's refusal of a region it cannot hold.
    fn refuse(&self, gap: RegionGap) -> Self::Error;
}

/// A member's operand: an earlier member's output, or an input row.
#[derive(Clone, Copy, Debug)]
enum Arg {
    Step(usize),
    Input(usize),
}

#[derive(Clone, Copy, Debug)]
struct Step {
    op: RegionOp,
    args: [Option<Arg>; 2],
    /// Its weight's index among its role's.
    weight: Option<u8>,
}

/// A formed region: its members, and the keys and weights its parameters bind, each in the order
/// the region's parameters of that role are numbered.
#[derive(Clone, Debug)]
pub struct Region<K, W> {
    steps: Vec<Step>,
    inputs: Vec<K>,
    gains: Vec<W>,
    scalars: Vec<W>,
    /// Each written member, with where it is stored.
    outputs: Vec<(usize, K)>,
    shape: TensorShape,
}

impl<K: Copy, W: Copy> Region<K, W> {
    /// Where each input row is loaded from.
    pub fn inputs(&self) -> &[K] {
        &self.inputs
    }

    /// Where each output row is stored.
    pub fn outputs(&self) -> impl Iterator<Item = K> + '_ {
        self.outputs.iter().map(|&(_, k)| k)
    }
}

/// The region of row program `steps` (tape order, `driver` last), whose rows are `shape`, read
/// off `src` under the limits of `rows`.
pub fn of_row_program<S: RowSource, F>(
    src: &mut S,
    rows: &RowFold<F>,
    folds: &TapeFolds<F>,
    steps: &[Option<SlotId>; ROW_PROGRAM_STEPS],
    driver: SlotId,
    shape: TensorShape,
) -> Result<Region<S::Key, S::Weight>, S::Error> {
    let members = (steps.iter().flatten())
        .map(|&s| Ok((s, RegionOp::of(src.op(s)?))))
        .collect::<Result<Vec<_>, _>>()?;
    let mut r = Region {
        steps: Vec::new(),
        inputs: Vec::new(),
        gains: Vec::new(),
        scalars: Vec::new(),
        outputs: Vec::new(),
        shape,
    };
    for (j, &(s, op)) in members.iter().enumerate() {
        let arity = op.map_or(1, RegionOp::arity);
        let mut args = [None; 2];
        for (k, arg) in args.iter_mut().enumerate().take(arity) {
            let k = OperandIx(k as u8);
            let earlier = match src.producer(s, k)? {
                Some(p) => members[..j].iter().position(|&(m, _)| m == p),
                None => None,
            };
            *arg = Some(match earlier {
                Some(at) => Arg::Step(at),
                None => Arg::Input(r.input(src, s, k, rows.inputs)?),
            });
        }
        let op = op.ok_or_else(|| src.refuse(RegionGap::NotARegionOp))?;
        let weight = match op.weight() {
            Some(role) => {
                let w = src.weight(s, role)?;
                let held = match role {
                    ParamRole::Gain => &mut r.gains,
                    _ => &mut r.scalars,
                };
                held.push(w);
                Some((held.len() - 1) as u8)
            }
            None => None,
        };
        r.steps.push(Step { op, args, weight });
    }
    for (j, &(s, _)) in members.iter().enumerate() {
        if s == driver || matches!(folds.role(s), StepRole::Epilogue { .. }) {
            let key = src.write(s)?;
            if r.outputs.len() == rows.outputs {
                return Err(src.refuse(RegionGap::TooMany(ParamRole::Output)));
            }
            r.outputs.push((j, key));
        }
    }
    Ok(r)
}

impl<K: Copy + PartialEq, W> Region<K, W> {
    /// The input operand `k` of `s` reads: its key's load, or a new one.
    fn input<S: RowSource<Key = K>>(
        &mut self,
        src: &mut S,
        s: SlotId,
        k: OperandIx,
        most: usize,
    ) -> Result<usize, S::Error> {
        let key = src.read(s, k)?;
        if let Some(at) = self.inputs.iter().position(|x| *x == key) {
            return Ok(at);
        }
        if self.inputs.len() == most {
            return Err(src.refuse(RegionGap::TooMany(ParamRole::Input)));
        }
        self.inputs.push(key);
        Ok(self.inputs.len() - 1)
    }
}

/// The element types a region is spelled at.
#[derive(Clone, Copy, Debug)]
pub struct RegionTypes {
    /// The rows'.
    pub act: FloatKind,
    /// The norms' gain rows'.
    pub gain: FloatKind,
    /// The scalar weights'.
    pub scalar: FloatKind,
}

/// A region as one TTIR module: its kernel ([`REGION_FUNC`]) and a declaration of each
/// [`LibFn`] it calls, with the kernel's signature.
pub struct RegionKernel {
    pub module: Module,
    pub sig: RegionSig,
}

impl RegionKernel {
    /// The region's kernel.
    pub fn kernel(&self) -> Option<&Func> {
        self.module.func(REGION_FUNC)
    }
}

/// `r` as a TTIR module, built by Triton's builder under the target's `rules`, at `types`.
pub fn region_kernel<R: Rules, K, W>(
    r: &Region<K, W>,
    rules: R,
    types: RegionTypes,
) -> tt::Result<RegionKernel> {
    let sig = RegionSig::of(r);
    let mut b = Builder::new(r, sig, rules, types)?;
    let mut values: Vec<ValueId> = Vec::with_capacity(r.steps.len());
    for step in &r.steps {
        let mut operands = [None; 2];
        for (v, arg) in operands.iter_mut().zip(step.args) {
            *v = match arg {
                Some(Arg::Step(j)) => Some(values[j]),
                Some(Arg::Input(i)) => Some(b.input(i)?),
                None => None,
            };
        }
        let [Some(a), b_operand] = operands else {
            return Err(tt::Error::new("a region step reads no operand", 0, 0));
        };
        values.push(b.step(step, a, b_operand)?);
    }
    for &(j, _) in &r.outputs {
        b.store(values[j])?;
    }
    Ok(b.finish())
}

/// The region's kernel under construction.
struct Builder<R: Rules> {
    sem: Semantic<R>,
    sig: RegionSig,
    types: RegionTypes,
    args: Vec<ValueId>,
    arg_types: Vec<Type>,
    /// The row this program runs at, and the column it starts at.
    at: [ValueId; 2],
    rows: Ext,
    cols: Ext,
    loaded: Vec<Option<ValueId>>,
    outputs: u8,
    norms: bool,
}

impl<R: Rules> Builder<R> {
    fn new<K, W>(
        r: &Region<K, W>,
        sig: RegionSig,
        rules: R,
        types: RegionTypes,
    ) -> tt::Result<Self> {
        let mut sem = Semantic::new(REGION_FUNC, rules);
        let (mut args, mut arg_types) = (Vec::new(), Vec::new());
        for p in sig.ptrs() {
            let elem = match p.role {
                ParamRole::Input | ParamRole::Output => types.act,
                ParamRole::Gain => types.gain,
                ParamRole::Scalar => types.scalar,
            };
            let ty = Type::ptr(Type::Float(elem));
            args.push(sem.new_block_arg(ty.clone(), Loc::Unknown));
            arg_types.push(ty);
        }
        let extent = |p, n: u32| {
            let ix = sig
                .ix(p)
                .ok_or_else(|| tt::Error::new("an extent outside the signature", 0, 0));
            ix.map(|ix| Ext::param(i64::from(n), ix))
        };
        let rows = extent(SigParam::Rows, r.shape.rows.len())?;
        let cols = extent(SigParam::Cols, r.shape.cols.len())?;
        let row = sem.program_id(0)?;
        let col = sem.scalar_constant(&Val::Int(0), Type::i32())?;
        Ok(Builder {
            sem,
            sig,
            types,
            args,
            arg_types,
            at: [row, col],
            rows,
            cols,
            loaded: vec![None; r.inputs.len()],
            outputs: 0,
            norms: false,
        })
    }

    /// The `tt.func` argument of pointer parameter `p`.
    fn ptr(&self, p: RegionParam) -> tt::Result<ValueId> {
        let at = self.sig.ptrs().position(|q| q == p);
        at.map(|at| self.args[at])
            .ok_or_else(|| tt::Error::new("a parameter outside the signature", 0, 0))
    }

    /// An i32 shape (`ty` i32) or i64 stride (`ty` i64) operand.
    fn int(&mut self, n: i64, ty: Type) -> tt::Result<ValueId> {
        self.sem.scalar_constant(&Val::Int(i128::from(n)), ty)
    }

    /// A descriptor over `p`'s rows, `[rows, cols]` in row blocks `[1, cols]`.
    fn rows_desc(&mut self, p: RegionParam) -> tt::Result<ValueId> {
        let base = self.ptr(p)?;
        let (m, n) = (self.rows.get(), self.cols.get());
        let shape = [self.int(m, Type::i32())?, self.int(n, Type::i32())?];
        let strides = [self.int(n, Type::i64())?, self.int(1, Type::i64())?];
        let block = Shape::from(vec![1, n]);
        let described = Shape::of([self.rows.clone(), self.cols.clone()]);
        let desc =
            (self.sem).make_tensor_descriptor(base, &shape, &strides, &block, Some(described))?;
        handle(desc)
    }

    /// Input row `i`, loaded at its first use.
    fn input(&mut self, i: usize) -> tt::Result<ValueId> {
        if let Some(v) = self.loaded[i] {
            return Ok(v);
        }
        let p = RegionParam {
            role: ParamRole::Input,
            ix: i as u8,
        };
        let desc = self.rows_desc(p)?;
        let v = self.sem.descriptor_load(desc, &self.at)?;
        self.loaded[i] = Some(v);
        Ok(v)
    }

    /// The row block's type at `elem`.
    fn block(&self, elem: Type) -> Type {
        Type::tensor(&[1, self.cols.get()], elem)
    }

    fn float(&mut self, v: f32) -> tt::Result<ValueId> {
        self.sem
            .scalar_constant(&Val::Float(f64::from(v)), Type::f32())
    }

    /// One member over its operands `a` and `b`.
    fn step(&mut self, step: &Step, a: ValueId, b: Option<ValueId>) -> tt::Result<ValueId> {
        let weight = |role| {
            let ix = step
                .weight
                .ok_or_else(|| tt::Error::new("a weight step with no weight", 0, 0));
            ix.map(|ix| RegionParam { role, ix })
        };
        let row = Shape::from(vec![1, self.cols.get()]);
        match step.op {
            RegionOp::Add => {
                let b = b.ok_or_else(|| tt::Error::new("an add with one operand", 0, 0))?;
                self.sem.add(&Val::Ir(a), &Val::Ir(b), false)
            }
            // The f32 island: `T(float(x) · scale)`.
            RegionOp::ScalarMul { scale } => {
                let wide = self.sem.cast(a, &Type::f32())?;
                let scale = self.float(scale)?;
                let scale = self.sem.splat(scale, &row)?;
                let y = self.sem.mul(&Val::Ir(wide), &Val::Ir(scale), false)?;
                self.sem.cast(y, &Type::Float(self.types.act))
            }
            RegionOp::ScalarWeightMul => {
                let w = self.ptr(weight(ParamRole::Scalar)?)?;
                let w = self.sem.load(w)?;
                let w = self.sem.splat(w, &row)?;
                self.sem.mul(&Val::Ir(a), &Val::Ir(w), false)
            }
            RegionOp::RmsNorm { eps, gain } => {
                let base = self.ptr(weight(ParamRole::Gain)?)?;
                let n = self.cols.get();
                let (shape, stride) = (self.int(n, Type::i32())?, self.int(1, Type::i64())?);
                let block = Shape::from(vec![n]);
                let described = Shape::of([self.cols.clone()]);
                let desc = (self.sem).make_tensor_descriptor(
                    base,
                    &[shape],
                    &[stride],
                    &block,
                    Some(described),
                )?;
                let g = self.sem.descriptor_load(handle(desc)?, &self.at[1..])?;
                let eps = self.float(eps)?;
                let offset = self.float(gain.offset())?;
                self.norms = true;
                let ty = self.sem.ty(a);
                let y = self
                    .sem
                    .call(LibFn::RmsNorm.name(), &[a, g, eps, offset], &[ty]);
                y.first()
                    .copied()
                    .ok_or_else(|| tt::Error::new("a call with no result", 0, 0))
            }
        }
    }

    /// `v` stored to the next output.
    fn store(&mut self, v: ValueId) -> tt::Result<()> {
        let p = RegionParam {
            role: ParamRole::Output,
            ix: self.outputs,
        };
        self.outputs += 1;
        let desc = self.rows_desc(p)?;
        self.sem.descriptor_store(desc, &self.at, v)
    }

    fn finish(mut self) -> RegionKernel {
        self.sem
            .emit_raw(Op::new(TtOp::Return.spelling(), Loc::Unknown));
        let mut blocks = self.sem.pop_frame();
        if let Some(b) = blocks.first_mut() {
            b.args = std::mem::take(&mut self.args);
        }
        let mut module = std::mem::take(&mut self.sem.module);
        module.funcs.push(Func {
            name: REGION_FUNC.to_string(),
            visibility: Visibility::Public,
            noinline: false,
            arg_types: std::mem::take(&mut self.arg_types),
            ret_types: Vec::new(),
            body: tt::Region { blocks },
            loc: Loc::Unknown,
        });
        if self.norms {
            let row = self.block(Type::Float(self.types.act));
            let gain = Type::tensor(&[self.cols.get()], Type::Float(self.types.gain));
            module.funcs.push(Func {
                name: LibFn::RmsNorm.name().to_string(),
                visibility: Visibility::Private,
                noinline: false,
                arg_types: vec![row.clone(), gain, Type::f32(), Type::f32()],
                ret_types: vec![row],
                body: tt::Region::default(),
                loc: Loc::Unknown,
            });
        }
        RegionKernel {
            module,
            sig: self.sig,
        }
    }
}

/// A descriptor's handle.
fn handle(desc: Val) -> tt::Result<ValueId> {
    match desc {
        Val::Desc { handle, .. } => Ok(handle),
        _ => Err(tt::Error::new("a descriptor with no handle", 0, 0)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    struct Untargeted;

    impl Rules for Untargeted {
        fn div_promotes_narrow_floats(self) -> bool {
            false
        }
        fn sanitize_overflow(self) -> bool {
            false
        }
    }

    /// granite's residual add, `x · 0.22 + h`: each step one op, the scale an f32 island, every
    /// load at its first use and the store last, each extent `described` by its constexpr.
    #[test]
    fn a_scaled_residual_add_is_spelled_op_for_op() {
        let r: Region<char, ()> = Region {
            steps: vec![
                Step {
                    op: RegionOp::ScalarMul { scale: 0.22 },
                    args: [Some(Arg::Input(0)), None],
                    weight: None,
                },
                Step {
                    op: RegionOp::Add,
                    args: [Some(Arg::Step(0)), Some(Arg::Input(1))],
                    weight: None,
                },
            ],
            inputs: vec!['x', 'h'],
            gains: Vec::new(),
            scalars: Vec::new(),
            outputs: vec![(1, 'h')],
            shape: TensorShape::lit(4, 64),
        };
        let types = RegionTypes {
            act: FloatKind::F16,
            gain: FloatKind::F16,
            scalar: FloatKind::F16,
        };
        let k = region_kernel(&r, Untargeted, types).expect("spells");
        let f = k.kernel().expect("a kernel");
        let ops: Vec<TtOp> = (f.body.blocks[0].ops.iter())
            .map(|o| TtOp::of(o).expect("in the vocabulary"))
            .filter(|t| *t != TtOp::Constant)
            .collect();
        use TtOp::*;
        let desc = [MakeTensorDescriptor];
        let want = [
            &[GetProgramId][..],
            &desc,
            &[DescriptorLoad, Extf, Mulf, Truncf],
            &desc,
            &[DescriptorLoad, Addf],
            &desc,
            &[DescriptorStore, Return],
        ]
        .concat();
        assert_eq!(ops, want);
        assert_eq!(f.arg_types.len(), 3, "x, h, and the stored h");
        let (rows, cols) = (k.sig.ix(SigParam::Rows), k.sig.ix(SigParam::Cols));
        assert_eq!((rows, cols), (Some(ParamIx(3)), Some(ParamIx(4))));
        let described = (k.module.values.iter()).find_map(|v| v.described.as_ref());
        let derives: Vec<_> = (described.expect("a described descriptor").exts())
            .map(|e| match e.derive() {
                Some(tt::Derive::Param(ix)) => Some(*ix),
                _ => None,
            })
            .collect();
        assert_eq!(derives, [rows, cols]);
        assert!(
            k.module.func(LibFn::RmsNorm.name()).is_none(),
            "no norm, no declaration"
        );
    }
}
