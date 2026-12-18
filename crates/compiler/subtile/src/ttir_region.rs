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
use scratchy_ttir::{self as tt, Ext, FloatKind, Func, Loc, Module, Op, ParamIx, Rules, Shape};
use scratchy_ttir::{Type, ValueId, Visibility};

use crate::subtile_ir::{EwKind, SubOp, TensorShape};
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

/// What a region's pointer parameter points at, in signature order.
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

impl ParamRole {
    pub const ALL: [ParamRole; 4] = [Self::Input, Self::Gain, Self::Scalar, Self::Output];
}

/// A pointer parameter: its role, and its index among that role's, in the order the region
/// first reads (or writes) each. Minted only by formation and [`RegionSig::ptrs`], so it always
/// names a parameter of its region.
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

/// A region kernel's parameters, in signature order: its inputs, gains, scalar weights and
/// outputs, each a `tt.func` argument in that order, then its rows and columns as constexprs.
/// A descriptor's `described` shape resolves each extent to the [`ParamIx`] it holds here.
#[derive(Clone, Copy, Debug)]
pub struct RegionSig {
    /// How many pointer parameters each role has, in [`ParamRole::ALL`] order.
    ptrs: [u8; 4],
}

impl RegionSig {
    /// The pointer parameters, in `tt.func` argument order.
    pub fn ptrs(self) -> impl Iterator<Item = RegionParam> {
        (ParamRole::ALL.into_iter().zip(self.ptrs))
            .flat_map(|(role, n)| (0..n).map(move |ix| RegionParam { role, ix }))
    }

    /// The `tt.func` argument `p` is.
    fn arg(self, p: RegionParam) -> usize {
        let before = self.ptrs[..p.role as usize].iter().map(|&n| usize::from(n));
        before.sum::<usize>() + usize::from(p.ix)
    }

    /// The rows' constexpr, after every pointer.
    pub fn rows(self) -> ParamIx {
        ParamIx(self.ptrs.iter().map(|&n| u32::from(n)).sum())
    }

    /// The columns' constexpr, after the rows'.
    pub fn cols(self) -> ParamIx {
        ParamIx(self.rows().0 + 1)
    }
}

/// Why a region cannot be formed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RegionGap {
    /// A member whose op a region does not hold: not an add, a norm or a scale.
    NotARegionOp,
    /// More distinct parameters of a role than the target's [`RowFold`] holds.
    TooMany(ParamRole),
}

/// What a target reads a region off: its members' ops and operands, and its own record of each
/// read, weight and write. [`of_members`] calls each once per occurrence, in program order.
pub trait RowSource {
    /// What the target names a member by.
    type Member: Copy + PartialEq;
    /// Where a row lives: two reads of one key are one load.
    type Key: Copy + PartialEq;
    /// What a weight parameter binds.
    type Weight: Copy;
    type Error;
    /// The op member `m` computes.
    fn op(&self, m: Self::Member) -> Result<&SubOp, Self::Error>;
    /// The member whose output operand `k` of `m` is, when a member's.
    fn producer(&self, m: Self::Member, k: OperandIx) -> Result<Option<Self::Member>, Self::Error>;
    /// Where operand `k` of `m` is read from.
    fn read(&mut self, m: Self::Member, k: OperandIx) -> Result<Self::Key, Self::Error>;
    /// The weight `m` reads in `role`.
    fn weight(&mut self, m: Self::Member, role: ParamRole) -> Result<Self::Weight, Self::Error>;
    /// Where `m`'s output is stored.
    fn write(&mut self, m: Self::Member) -> Result<Self::Key, Self::Error>;
    /// The target's refusal of a region it cannot hold.
    fn refuse(&self, gap: RegionGap) -> Self::Error;
}

/// A member's operand: an earlier member's output, or an input row.
#[derive(Clone, Copy, Debug)]
enum Arg {
    Step(usize),
    Input(usize),
}

/// A region member: its op over its operands and the weight parameter it reads.
#[derive(Clone, Copy, Debug)]
enum Step {
    Add(Arg, Arg),
    /// Over its operand, its gain row, epsilon and gain offset.
    RmsNorm(Arg, RegionParam, f32, f32),
    ScalarWeightMul(Arg, RegionParam),
    ScalarMul(Arg, f32),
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
/// off `src` under the limits of `rows`: a member is written when it drives the program or the
/// folds made it an epilogue.
pub fn of_row_program<S: RowSource<Member = SlotId>, F>(
    src: &mut S,
    rows: &RowFold<F>,
    folds: &TapeFolds<F>,
    steps: &[Option<SlotId>; ROW_PROGRAM_STEPS],
    driver: SlotId,
    shape: TensorShape,
) -> Result<Region<S::Key, S::Weight>, S::Error> {
    let written = |s| s == driver || matches!(folds.role(s), StepRole::Epilogue { .. });
    let members: Vec<_> = steps.iter().flatten().map(|&s| (s, written(s))).collect();
    of_members(src, rows, &members, shape)
}

/// The region of `members` (each with whether it is written; tape order), whose rows are `shape`,
/// read off `src` under the limits of `rows`.
pub fn of_members<S: RowSource, F>(
    src: &mut S,
    rows: &RowFold<F>,
    members: &[(S::Member, bool)],
    shape: TensorShape,
) -> Result<Region<S::Key, S::Weight>, S::Error> {
    let ops = (members.iter())
        .map(|&(m, _)| Ok(*src.op(m)?))
        .collect::<Result<Vec<SubOp>, _>>()?;
    let mut r = Region {
        steps: Vec::new(),
        inputs: Vec::new(),
        gains: Vec::new(),
        scalars: Vec::new(),
        outputs: Vec::new(),
        shape,
    };
    for (j, (&(m, _), op)) in members.iter().zip(ops).enumerate() {
        let earlier = &members[..j];
        let x = r.arg(src, earlier, m, OperandIx(0), rows.inputs)?;
        let step = match op {
            SubOp::Elementwise(EwKind::Add) => {
                Step::Add(x, r.arg(src, earlier, m, OperandIx(1), rows.inputs)?)
            }
            SubOp::ScalarMul { scale } => Step::ScalarMul(x, scale),
            SubOp::RmsNorm { eps, gain } => {
                let g = r.weight(src, m, ParamRole::Gain)?;
                Step::RmsNorm(x, g, eps, gain.offset())
            }
            SubOp::ScalarWeightMul => {
                Step::ScalarWeightMul(x, r.weight(src, m, ParamRole::Scalar)?)
            }
            _ => return Err(src.refuse(RegionGap::NotARegionOp)),
        };
        r.steps.push(step);
    }
    for (j, &(m, written)) in members.iter().enumerate() {
        if written {
            let key = src.write(m)?;
            if r.outputs.len() == rows.outputs {
                return Err(src.refuse(RegionGap::TooMany(ParamRole::Output)));
            }
            r.outputs.push((j, key));
        }
    }
    Ok(r)
}

impl<K: Copy + PartialEq, W> Region<K, W> {
    /// Operand `k` of `m`: an `earlier` member's output, else its key's load (a new one when no
    /// earlier read loaded that key).
    fn arg<S: RowSource<Key = K, Weight = W>>(
        &mut self,
        src: &mut S,
        earlier: &[(S::Member, bool)],
        m: S::Member,
        k: OperandIx,
        most: usize,
    ) -> Result<Arg, S::Error> {
        if let Some(p) = src.producer(m, k)?
            && let Some(at) = earlier.iter().position(|&(e, _)| e == p)
        {
            return Ok(Arg::Step(at));
        }
        let key = src.read(m, k)?;
        if let Some(at) = self.inputs.iter().position(|x| *x == key) {
            return Ok(Arg::Input(at));
        }
        if self.inputs.len() == most {
            return Err(src.refuse(RegionGap::TooMany(ParamRole::Input)));
        }
        self.inputs.push(key);
        Ok(Arg::Input(self.inputs.len() - 1))
    }

    /// The weight `m` reads in `role`, as the next parameter of that role.
    fn weight<S: RowSource<Key = K, Weight = W>>(
        &mut self,
        src: &mut S,
        m: S::Member,
        role: ParamRole,
    ) -> Result<RegionParam, S::Error> {
        let held = match role {
            ParamRole::Gain => &mut self.gains,
            _ => &mut self.scalars,
        };
        held.push(src.weight(m, role)?);
        let ix = (held.len() - 1) as u8;
        Ok(RegionParam { role, ix })
    }
}

impl<K, W> Region<K, W> {
    /// Its kernel's signature: a pointer per input, gain, scalar weight and output.
    fn sig(&self) -> RegionSig {
        let held = [self.inputs.len(), self.gains.len(), self.scalars.len()];
        let [i, g, s] = held.map(|n| n as u8);
        RegionSig {
            ptrs: [i, g, s, self.outputs.len() as u8],
        }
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

/// A region as one TTIR module: its kernel ([`REGION_FUNC`], the module's first function) and a
/// declaration of each [`LibFn`] it calls, with the kernel's signature.
pub struct RegionKernel {
    pub module: Module,
    pub sig: RegionSig,
}

impl RegionKernel {
    /// The region's kernel.
    pub fn kernel(&self) -> &Func {
        &self.module.funcs[0]
    }
}

/// `r` as a TTIR module, built by Triton's builder under the target's `rules`, at `types`.
pub fn region_kernel<R: Rules, K, W>(
    r: &Region<K, W>,
    rules: R,
    types: RegionTypes,
) -> tt::Result<RegionKernel> {
    let mut b = Builder::new(r, rules, types)?;
    let mut values: Vec<ValueId> = Vec::with_capacity(r.steps.len());
    for &step in &r.steps {
        let v = b.step(step, &values)?;
        values.push(v);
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
    fn new<K, W>(r: &Region<K, W>, rules: R, types: RegionTypes) -> tt::Result<Self> {
        let sig = r.sig();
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
        let row = sem.program_id(0)?;
        let col = sem.scalar_constant(&Val::Int(0), Type::i32())?;
        Ok(Builder {
            sem,
            sig,
            types,
            args,
            arg_types,
            at: [row, col],
            rows: Ext::param(i64::from(r.shape.rows.len()), sig.rows()),
            cols: Ext::param(i64::from(r.shape.cols.len()), sig.cols()),
            loaded: vec![None; r.inputs.len()],
            outputs: 0,
            norms: false,
        })
    }

    /// An i32 shape (`ty` i32) or i64 stride (`ty` i64) operand.
    fn int(&mut self, n: i64, ty: Type) -> tt::Result<ValueId> {
        self.sem.scalar_constant(&Val::Int(i128::from(n)), ty)
    }

    /// A descriptor over `p`, a row-major tensor of `dims`, read in blocks of its last dim.
    fn desc(&mut self, p: RegionParam, dims: &[Ext]) -> tt::Result<ValueId> {
        let base = self.args[self.sig.arg(p)];
        let (mut shape, mut strides) = (Vec::new(), Vec::new());
        for d in dims {
            shape.push(self.int(d.get(), Type::i32())?);
        }
        for k in 1..=dims.len() {
            let stride = dims[k..].iter().map(Ext::get).product();
            strides.push(self.int(stride, Type::i64())?);
        }
        let block: Vec<i64> = (dims.iter().enumerate())
            .map(|(k, d)| if k + 1 == dims.len() { d.get() } else { 1 })
            .collect();
        let described = Some(Shape::of(dims.to_vec()));
        (self.sem).tensor_descriptor(base, &shape, &strides, &Shape::from(block), described)
    }

    /// Operand `a`: a member's value, or input row `i` loaded at its first use.
    fn operand(&mut self, a: Arg, values: &[ValueId]) -> tt::Result<ValueId> {
        let i = match a {
            Arg::Step(j) => return Ok(values[j]),
            Arg::Input(i) => i,
        };
        if let Some(v) = self.loaded[i] {
            return Ok(v);
        }
        let p = RegionParam {
            role: ParamRole::Input,
            ix: i as u8,
        };
        let dims = [self.rows.clone(), self.cols.clone()];
        let desc = self.desc(p, &dims)?;
        let v = self.sem.descriptor_load(desc, &self.at)?;
        self.loaded[i] = Some(v);
        Ok(v)
    }

    fn float(&mut self, v: f32) -> tt::Result<ValueId> {
        self.sem
            .scalar_constant(&Val::Float(f64::from(v)), Type::f32())
    }

    /// One member, over the values of the members before it.
    fn step(&mut self, step: Step, values: &[ValueId]) -> tt::Result<ValueId> {
        let row = Shape::from(vec![1, self.cols.get()]);
        match step {
            Step::Add(a, b) => {
                let (a, b) = (self.operand(a, values)?, self.operand(b, values)?);
                self.sem.add(&Val::Ir(a), &Val::Ir(b), false)
            }
            // The f32 island: `T(float(x) · scale)`.
            Step::ScalarMul(x, scale) => {
                let x = self.operand(x, values)?;
                let wide = self.sem.cast(x, &Type::f32())?;
                let scale = self.float(scale)?;
                let scale = self.sem.splat(scale, &row)?;
                let y = self.sem.mul(&Val::Ir(wide), &Val::Ir(scale), false)?;
                self.sem.cast(y, &Type::Float(self.types.act))
            }
            Step::ScalarWeightMul(x, scalar) => {
                let x = self.operand(x, values)?;
                let w = self.sem.load(self.args[self.sig.arg(scalar)])?;
                let w = self.sem.splat(w, &row)?;
                self.sem.mul(&Val::Ir(x), &Val::Ir(w), false)
            }
            Step::RmsNorm(x, gain, eps, offset) => {
                let x = self.operand(x, values)?;
                let cols = [self.cols.clone()];
                let desc = self.desc(gain, &cols)?;
                let g = self.sem.descriptor_load(desc, &self.at[1..])?;
                let (eps, offset) = (self.float(eps)?, self.float(offset)?);
                self.norms = true;
                let (callee, ty) = (LibFn::RmsNorm.name(), self.sem.ty(x));
                Ok(self.sem.call1(callee, &[x, g, eps, offset], ty))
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
        let dims = [self.rows.clone(), self.cols.clone()];
        let desc = self.desc(p, &dims)?;
        self.sem.descriptor_store(desc, &self.at, v)
    }

    fn finish(mut self) -> RegionKernel {
        self.sem.emit_raw(Op::new(TtOp::Return, Loc::Unknown));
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
            let row = Type::tensor(&[1, self.cols.get()], Type::Float(self.types.act));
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
                Step::ScalarMul(Arg::Input(0), 0.22),
                Step::Add(Arg::Step(0), Arg::Input(1)),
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
        let f = k.kernel();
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
        let (rows, cols) = (k.sig.rows(), k.sig.cols());
        assert_eq!((rows, cols), (ParamIx(3), ParamIx(4)));
        let described = (k.module.values.iter()).find_map(|v| v.described.as_ref());
        let derives: Vec<_> = (described.expect("a described descriptor").exts())
            .map(|e| match e.derive() {
                Some(tt::Derive::Param(ix)) => Some(*ix),
                _ => None,
            })
            .collect();
        assert_eq!(derives, [Some(rows), Some(cols)]);
        assert!(
            k.module.func(LibFn::RmsNorm.name()).is_none(),
            "no norm, no declaration"
        );
    }
}
