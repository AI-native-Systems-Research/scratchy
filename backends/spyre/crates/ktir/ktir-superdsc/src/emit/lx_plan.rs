//! ⭐⭐ THE SCRATCHPAD PLAN — torch-spyre's LX planning for one lowered function: which of the
//! intermediates it mints stay in each core's LX instead of making an HBM round trip between the op
//! that writes them and the ops that read them.
//!
//! torch-spyre plans LX after work division (`torch_spyre/_inductor/passes.py`: `_distribute_work`,
//! then `_maybe_scratchpad_planning`). Its allocator (`scratchpad/allocator.py`) keeps a buffer out
//! of LX for the reasons `_BufferResidencyChecks` names — among them a tensor read as indices or
//! through them (`indirect`), one an op walks a trip at a time (`advancing`), and one whose producer
//! and consumers hand each core a different slice (`core_division`: "a resident producer must match
//! every consumer", `exhaustive_search.py`) — and places the rest to minimise the HBM bytes left
//! unpinned. Its compiled paged attention is the result: every trip intermediate and the carried
//! running max, sum and output sit in LX, and only the pages, the page table and the mask come from
//! HBM.
//!
//! Here the same plan runs over the descriptors themselves. The function is lowered once on a copy
//! of the layout with the probe on ([`BundleLayout::lx_probe`]), which logs how every op slices
//! every tensor it names (the signature the core-local read law compares, `emit::core_slices`).
//! A tensor this function minted is a candidate when every op touching it hands each core the same
//! bytes and none reads it through an index or a trip at a time, and the candidates are placed as
//! torch-spyre's greedy solver places them (`scratchpad/greedy_solver.py`): by lifetime, so two
//! tensors live at disjoint times share bytes, in the window the pins leave
//! ([`crate::placement::lx_window_fits`]). The plan reaches the real lowering through one point,
//! [`BundleLayout::synth_df`], and the read law re-checks every op against it there.

use std::collections::{BTreeMap, BTreeSet};

use super::EmittedOp;
use super::lower_ktir_to_superdsc::{Error, err};
use crate::ktir_node::KtirNode;
use crate::place::{PlaceId, SynthId};
use crate::placement::{
    BundleLayout, LiveBand, LiveHeldTop, LiveSlotFloor, LxPin, LxPlanWindow, LxProbe, LxShare,
    LxTouch, PinDivision, ResultPlacement, WalkDivision, WriterDivision, WriterOffers,
};

/// The 128-byte pin granularity [`BundleLayout::synth_lx_core_local`] reserves at.
const PIN_ALIGN: u64 = 128;

/// A node's mint record ([`KtirNode::minted`]), as one candidate's probe left it.
type MintRecord = std::collections::HashMap<crate::ktir_node::MintKey, u32>;

/// One tensor the plan keeps in LX: its id, one core's slice, and where that slice sits in the
/// plan's window (an offset into the bytes [`BundleLayout::reserve_lx_plan`] reserves).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Candidate {
    tid: u32,
    per_core: u64,
    at: u64,
}

/// The best candidate the plan has scored: its device time, its choice, what it keeps in LX, and
/// the mint record its probe left (the real lowering replays that record).
#[derive(Default)]
struct Scored {
    time: ktir_core::ddl_binds::DeviceTime,
    choice: Choice,
    kept: Vec<Candidate>,
    minted: MintRecord,
}

/// A tensor's lifetime over the function's ops in program order: from its first use to one past its
/// last (torch-spyre's `LifetimeBoundBuffer::start_time` / `end_time`, `plan_solver.py`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Lifetime {
    start: usize,
    end: usize,
}

/// One op as the lifetimes read it: whether it is in the walk's body, and each tensor it names with
/// whether it reads it.
type OpUses<'a> = (bool, Vec<(&'a str, bool)>);

/// One candidate the plan probes: its row groups ([`BundleLayout::lx_division`]), whether the ops
/// take their writers' offers ([`BundleLayout::lx_writers`]), and where its lane-for-lane results
/// go ([`BundleLayout::result_placement`]). The default is the ops' own, with the tree's placement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Choice {
    groups: Option<WalkDivision>,
    writers: WriterDivision,
    placement: ResultPlacement,
}

/// Plan `node`'s function into `layout` ([`BundleLayout::lx_planned`], [`BundleLayout::lx_division`]).
/// `probe` lowers the function into the layout it is handed; it runs on copies of `layout`, once per
/// candidate division, and its descriptors are thrown away. Run before the real lowering, which
/// [`check`] then holds to the plan.
///
/// ⭐ THE DIVISION IS PLANNED WITH THE RESIDENCY, as torch-spyre co-optimises them
/// (`co_optimizing_lx_planning`): each candidate — the ops' own divisions, one row group per batch of
/// the program's batched contractions (torch-spyre's decode trip, one kv head a core), each batch's
/// rows over the cores the batches leave (its grouped expert trip, `work_div {G, T}`), and the
/// program's per-head rows held query-row-major and split into chunks (its prompt trip,
/// [`crate::placement::WalkDivision::HeadsInner`]) — is probed, and the one the device runs soonest
/// wins: its probe's device time with the tensors it keeps in LX ([`super::device_time`], the one
/// count the expert group's verdict reads), so a value left in HBM costs its bytes at its write and
/// at each of its reads, not once as its size. A tie keeps the ops' own.
///
/// ⭐ AND THE OPS' WRITERS' DIVISIONS ([`crate::work::EwDivision::Writer`]): an op reading what the op
/// before it wrote may offer that op's split, which hands each core back what its own core wrote — the
/// value can then stay in LX. Taking the offers is one more candidate, scored the same way, probed only
/// when the ops' own probe saw an offer ([`LxProbe::offers`]), so a program that makes none pays no
/// second probe.
///
/// ⭐ A RESULT WRITTEN OVER ITS DYING OPERAND IS A PLACEMENT, AND THE PLAN CHOOSES IT AS IT CHOOSES A
/// DIVISION ([`ResultPlacement`]). Each division is probed with every result in a buffer of its own;
/// only where that probe leaves a value the residency law accepts in HBM for want of room
/// ([`Residency::crowded`]) is it probed again with each lane-for-lane result over the operand it
/// reads for the last time, and that placement is kept only where its device time comes out
/// strictly lower. Where every value fits, the second placement can free no room a value needs, so
/// it is never probed and the tree's placement stays; a value left out for its slice is left out
/// under either.
///
/// ⭐ ONCE PER PROGRAM. A program already planned into this layout ([`KtirNode::lx_plan`], its
/// pinned tensors still planned here) lowers under that plan again, with the tensors it minted: a card
/// bake lowers each program twice into one layout (the pass that declares the bundle's synthetics,
/// then the real one), and planning the second time would plan around the first time's own pins.
///
/// Returns the window this call reserved, for the caller to hand back once the program has
/// lowered ([`BundleLayout::release_lx_plan`]); `None` when it replayed an earlier plan and
/// reserved nothing.
pub(crate) fn plan<T: crate::collective::Tp>(
    node: &KtirNode,
    layout: &BundleLayout,
    probe: impl Fn(&BundleLayout) -> Result<Vec<EmittedOp<T>>, Error>,
) -> Result<Option<LxPlanWindow>, Error> {
    let done = node
        .lx_plan
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    if let Some(done) = done
        && done
            .pinned
            .iter()
            .all(|id| layout.lx_planned.borrow().contains_key(id))
    {
        layout.lx_division.set(done.division);
        layout.lx_writers.set(done.writers);
        layout.result_placement.set(done.placement);
        layout.lx_floor.set(Some(done.floor));
        return Ok(None);
    }
    let minted = || -> BTreeSet<u32> {
        node.minted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .copied()
            .collect()
    };
    let record = || {
        node.minted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    };
    let mut best: Option<Scored> = None;
    // The lowest op-local slot this program holds, folded over its probes (each claims the same
    // pins, and the own division's always runs): its plan stays below it, as every core-local pin
    // the program declares does.
    let mut floor = LiveSlotFloor::OPEN;
    // The ops' own division first, so a tie keeps it; taking the writers' offers joins once the
    // ops' own probe has seen one, and the second placement right after a probe that crowded the
    // window. Each batch count is one batch a core group: its rows whole, and its rows over the
    // cores the batches leave.
    let own = Choice::default();
    let mut candidates: Vec<Choice> = std::iter::once(None)
        .chain(
            batch_groups(node)
                .into_iter()
                .flat_map(|(batches, rows)| {
                    let runs = crate::work::batch_row_runs(batches, crate::device_gen::BUILD_CORES)
                        .filter(|runs| runs.get() > 1);
                    std::iter::once(std::num::NonZeroU32::MIN)
                        .chain(runs)
                        .map(move |chunks| WalkDivision::Batches {
                            batches,
                            rows,
                            chunks,
                        })
                })
                .chain(heads_inner(node))
                .map(Some),
        )
        .map(|groups| Choice { groups, ..own })
        .collect();
    // Every probe mints from the record the plan started with: a division that mints in another
    // order would otherwise find a key an earlier probe recorded under a tid this probe has since
    // handed to a different value, and address the two as one tensor.
    let initial = record();
    let mut next = 0;
    while let Some(&choice) = candidates.get(next) {
        next += 1;
        *node.minted.lock().unwrap_or_else(|p| p.into_inner()) = initial.clone();
        let copy = layout.clone();
        copy.lx_division.set(choice.groups);
        copy.lx_writers.set(choice.writers);
        copy.result_placement.set(choice.placement);
        *copy.lx_probe.borrow_mut() = Some(LxProbe::binding(PinDivision::RowsFirst));
        // A division or placement the program cannot take — a form that refuses its shape, a
        // writer's split the reader's bytes do not pay for — is no candidate, as torch-spyre's search
        // drops an illegal split; the ops' own division, with the tree's placement, must lower.
        let ops = match probe(&copy) {
            Ok(ops) => ops,
            Err(_) if choice != own => continue,
            Err(e) => return Err(e),
        };
        let (touches, offers) = copy
            .lx_probe
            .borrow_mut()
            .take()
            .map_or((Vec::new(), WriterOffers::None), |p| (p.log, p.offers));
        if choice == own && offers == WriterOffers::Made {
            candidates.push(Choice {
                writers: WriterDivision::Taken,
                ..own
            });
        }
        let life = lifetimes(ops.iter().map(|e| {
            (
                e.walk.is_some(),
                e.arg_bindings
                    .iter()
                    .map(|a| (a.buffer.as_str(), a.is_input))
                    .collect(),
            )
        }));
        floor = floor.min(LiveSlotFloor::of_program(
            &copy,
            ops.iter()
                .flat_map(|e| e.arg_bindings.iter())
                .filter_map(|a| copy.id_of(&a.buffer)),
        ));
        let residency = choose(&touches, &minted(), &life, layout.lx_plan_room_below(floor));
        // A probe that left a value out for want of room is probed next with each lane-for-lane
        // result over the operand it reads for the last time.
        if residency.crowded && choice.placement == ResultPlacement::Minted {
            candidates.insert(
                next,
                Choice {
                    placement: ResultPlacement::OverDyingOperand,
                    ..choice
                },
            );
        }
        // A form that needs a tensor core-local takes this division only if the plan keeps it there.
        let kept_names: BTreeSet<String> = residency
            .kept
            .iter()
            .map(|c| crate::place::act_name(c.tid))
            .collect();
        if touches
            .iter()
            .any(|t| t.share == LxShare::Required && !kept_names.contains(&t.tensor))
        {
            continue;
        }
        let time = super::device_time(&ops, &copy, &kept_names);
        if best.as_ref().is_none_or(|b| time < b.time) {
            best = Some(Scored {
                time,
                choice,
                kept: residency.kept,
                minted: record(),
            });
        }
    }
    let Scored {
        choice,
        kept: chosen,
        minted: minted_under,
        ..
    } = best.unwrap_or_default();
    // The real lowering mints as the chosen candidate's probe did, so the record it replays is that
    // probe's, whichever candidate ran last.
    *node.minted.lock().unwrap_or_else(|p| p.into_inner()) = minted_under;
    layout.lx_division.set(choice.groups);
    layout.lx_writers.set(choice.writers);
    layout.result_placement.set(choice.placement);
    layout.lx_floor.set(Some(floor));
    let pinned: Vec<PlaceId> = chosen.iter().map(|c| PlaceId::Act(c.tid)).collect();
    let reach = chosen
        .iter()
        .map(|c| c.at + pin_bytes(c.per_core))
        .max()
        .unwrap_or(0);
    let window = layout.reserve_lx_plan(reach);
    let base = window.base();
    layout
        .lx_planned
        .borrow_mut()
        .extend(chosen.into_iter().map(|c| {
            (
                PlaceId::Act(c.tid),
                crate::placement::LxPin {
                    per_core: c.per_core,
                    at: base + c.at,
                    binds: PinDivision::RowsFirst,
                },
            )
        }));
    *node.lx_plan.lock().unwrap_or_else(|p| p.into_inner()) = Some(crate::ktir_node::WalkPlan {
        division: choice.groups,
        writers: choice.writers,
        placement: choice.placement,
        pinned,
        floor,
    });
    Ok(Some(window))
}

/// The batches of `node`'s batched contractions and each batch's rows — `linalg.batch_matmul`'s
/// `[b, m, n]` leading two extents, distinct and in order: the row-group counts the plan probes.
fn batch_groups(node: &KtirNode) -> Vec<(u32, u32)> {
    let mut groups: Vec<(u32, u32)> = Vec::new();
    for op in node.func.ops_deep() {
        if op.op_type != ktir_core::opkind::OpKind::LinalgBatchMatmul {
            continue;
        }
        if let Some([b, m, _]) = op
            .result_type
            .and_then(|t| t.dims())
            .map(<[i64]>::to_vec)
            .as_deref()
            && let (Ok(b), Ok(m)) = (u32::try_from(*b), u32::try_from(*m))
            && b > 1
            && !groups.contains(&(b, m))
        {
            groups.push((b, m));
        }
    }
    groups
}

/// The query-row-major division of a program that lays per-head rows head-major — a
/// `linalg.transpose` `[1, 0, 2]` of `[rows, heads, width]`, spyre-inference's
/// `q_rows.reshape(P, num_heads, D).transpose(0, 1)` — with more than one row a head: its rows split
/// into as many whole chunks as the cores take ([`crate::work::core_split`]). `None` for a program
/// with no such relayout or one row a head (a decode step: its rows are its heads).
fn heads_inner(node: &KtirNode) -> Option<WalkDivision> {
    node.func.ops_deep().into_iter().find_map(|op| {
        let is_102 = op.op_type == ktir_core::opkind::OpKind::LinalgTranspose
            && op.attributes.iter().any(|(k, v)| {
                matches!(
                    (k, v),
                    (ktir_core::attrkey::AttrKey::Permutation, ktir_core::ir::Attr::IntList(p))
                        if *p == [1, 0, 2]
                )
            });
        let [_, rows, _] = op.result_type?.dims()? else {
            return None;
        };
        let rows = u32::try_from(*rows).ok()?;
        (is_102 && rows > 1).then(|| WalkDivision::HeadsInner {
            chunks: crate::work::core_split(rows, crate::device_gen::BUILD_CORES),
        })
    })
}

/// After the real lowering: every tensor the plan kept in LX was minted and declared there. A plan
/// naming a tid the lowering never minted means the two lowerings diverged, and nothing the plan
/// promised would hold.
pub(crate) fn check(layout: &BundleLayout, what: &str) -> Result<(), Error> {
    for id in layout.lx_planned.borrow().keys() {
        let name = id.to_string();
        if !layout.lx_core_local(&name) {
            return err(format!(
                "{what}: the scratchpad plan keeps {name} in LX, but the lowering never declared it \
                 — the probe and the real lowering minted different tensors"
            ));
        }
    }
    Ok(())
}

/// One core's slice of a tensor as a pin holds it: whole 128-byte units.
fn pin_bytes(per_core: u64) -> u64 {
    per_core.max(1).div_ceil(PIN_ALIGN) * PIN_ALIGN
}

/// torch-spyre's liveness (`calculate_liveness`) over the probe's ops in program order, widened as
/// `counted_loop_lifetime_overrides` widens it (`scratchpad/utils.py:139`): the walk's body is ONE
/// textual copy of every trip, so a tensor born outside the body (or never written) and read inside
/// it is live for the body's whole span — the next trip reads it again after the body's last op —
/// while a tensor the body itself writes keeps its own lifetime in each trip.
fn lifetimes<'a>(ops: impl IntoIterator<Item = OpUses<'a>>) -> BTreeMap<&'a str, Lifetime> {
    let ops: Vec<OpUses<'a>> = ops.into_iter().collect();
    let mut life: BTreeMap<&str, Lifetime> = BTreeMap::new();
    let mut born_in_body: BTreeMap<&str, bool> = BTreeMap::new();
    for (i, (in_body, uses)) in ops.iter().enumerate() {
        // Where a tensor is born: the first op that writes it, an op's writes before its reads; a
        // tensor read before anything writes it is born outside every loop.
        for &(name, _) in uses.iter().filter(|&&(_, read)| !read) {
            born_in_body.entry(name).or_insert(*in_body);
        }
        for &(name, _) in uses.iter().filter(|&&(_, read)| read) {
            born_in_body.entry(name).or_insert(false);
        }
        for &(name, _) in uses {
            life.entry(name)
                .and_modify(|l| l.end = i + 1)
                .or_insert(Lifetime {
                    start: i,
                    end: i + 1,
                });
        }
    }
    let body: Vec<usize> = (0..ops.len()).filter(|&i| ops[i].0).collect();
    if let (Some(&first), Some(&last)) = (body.first(), body.last()) {
        for &i in &body {
            for &(name, read) in &ops[i].1 {
                if read && !born_in_body.get(name).copied().unwrap_or(false) {
                    let l = life.get_mut(name).expect("a named tensor has a lifetime");
                    l.start = l.start.min(first);
                    l.end = l.end.max(last + 1);
                }
            }
        }
    }
    life
}

/// What [`choose`] keeps in LX of one probe, and whether it left out a value for want of room.
struct Residency {
    kept: Vec<Candidate>,
    /// Some value the residency law accepts found no room in the window ([`place`]) — as against
    /// one left out for its slice, which no placement of the bytes can help.
    crowded: bool,
}

/// torch-spyre's residency verdict and placement over the probe's log: a minted tensor every op
/// hands out identically is a candidate, its slice as far as any op reads it; and the candidates are
/// placed by [`place`] in `free` bytes of the pin window.
fn choose(
    touches: &[LxTouch],
    minted: &BTreeSet<u32>,
    life: &BTreeMap<&str, Lifetime>,
    free: u64,
) -> Residency {
    let mut by_tensor: BTreeMap<&str, Vec<&LxShare>> = BTreeMap::new();
    for t in touches.iter().filter(|t| t.share != LxShare::Required) {
        by_tensor
            .entry(t.tensor.as_str())
            .or_default()
            .push(&t.share);
    }
    let candidates: Vec<(u32, u64, Lifetime)> = minted
        .iter()
        .filter_map(|&tid| {
            let name = crate::place::act_name(tid);
            let per_core = one_slice(by_tensor.get(name.as_str())?)?;
            let lifetime = *life.get(name.as_str())?;
            Some((tid, per_core, lifetime))
        })
        .collect();
    let kept = place(&candidates, |_| 0..free);
    Residency {
        crowded: kept.len() < candidates.len(),
        kept,
    }
}

/// ⭐ THE RESIDENCY LAW — the slice of a tensor every op touching it hands each core, when they all
/// hand out the same one: each core's bytes, as far as any op reads them (a stick-plane window
/// reaches its plane, `emit::stick_plane`). `None` when one op slices it otherwise, walks it a trip
/// at a time, reads it through an index or from an offset, or needs it core-local by its form.
fn one_slice(shares: &[&LxShare]) -> Option<u64> {
    let LxShare::Slices { corners, .. } = shares.first()? else {
        return None;
    };
    let mut per_core = 0u64;
    shares
        .iter()
        .all(|s| match s {
            LxShare::Slices { bytes, corners: c } if c == corners => {
                per_core = per_core.max(*bytes);
                true
            }
            _ => false,
        })
        .then_some(per_core)
}

/// How one op touches one tensor ([`ProgramProbe`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Reads,
    Writes,
}

/// One program of a bundle, as the bundle's probes lowered it ([`plan_bundle`]): each op's tensors,
/// with how the op touches each, how each op hands each tensor out to its cores under each
/// division a kept value can bind, and the top of the LX bytes the program held as it lowered
/// into the layout ([`BundleLayout::lx_held_over`]).
pub struct ProgramProbe {
    pub ops: Vec<Vec<(PlaceId, Access)>>,
    pub shares: ProbeShares,
    pub held: LiveHeldTop,
}

/// How a program's ops hand each tensor out to their cores, once per probe ([`LxProbe::binds`]): with
/// every candidate a pin binding its ops' own division, and with every candidate binding rows first.
pub struct ProbeShares {
    pub own: Vec<(PlaceId, LxShare)>,
    pub rows_first: Vec<(PlaceId, LxShare)>,
}

impl ProbeShares {
    /// The shares the probe binding `binds` logged.
    fn of(&self, binds: PinDivision) -> &[(PlaceId, LxShare)] {
        match binds {
            PinDivision::Own => &self.own,
            PinDivision::RowsFirst => &self.rows_first,
        }
    }
}

/// What [`plan_bundle`] keeps in LX: each value with its pin in its span's band ([`LiveBand`]), and
/// how far the pins reach.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BundlePlan {
    pins: Vec<(SynthId, LxPin)>,
    reach: u64,
}

impl BundlePlan {
    /// Hold the plan's bytes ([`BundleLayout::hold_lx_bundle_plan`]) and declare each kept value
    /// core-local at its pin, so the real pass reads and writes it in LX.
    pub fn declare(&self, layout: &BundleLayout) {
        if self.pins.is_empty() {
            return;
        }
        layout.hold_lx_bundle_plan(self.reach);
        for &(id, pin) in &self.pins {
            layout.synth_lx_planned(id, pin);
        }
    }
}

/// ⭐ THE BUNDLE'S SCRATCHPAD PLAN — torch-spyre plans every buffer of its graph, and [`plan`] sees
/// one program at a time and only the tensors that program mints, so a value one program writes and
/// a LATER program of the same bundle reads (a norm's output into the fp8 quantize, a dequantized
/// matmul into silu·mul), and an intermediate the lowering invents inside one program (silu·mul's
/// `silu(gate)`), made an HBM round trip. This plans those, over every program of every bundle in
/// program order, by the same law as within a program. A value is kept when:
/// - `keepable` names it: an intermediate the bundle places or a synthetic the lowering declared,
///   never a step input, an output, a weight, a KV page or the receive window, and never a
///   collective's operand, which a send reads from HBM;
/// - it is not core-local already (a program's own plan or form put it in LX);
/// - exactly one bundle touches it;
/// - the first op to touch it writes it and the last one reads it, so it is born and dies inside the
///   bundle — a value carried from one layer's replay to the next, or read by the host or by a later
///   bundle, is not;
/// - every op touching it hands each core the same slice ([`one_slice`]) under the division it binds
///   ([`bindings`]): its ops' own when they agree there, else rows first.
///
/// The kept values are placed by their lifetimes, in program steps, each in its span's band
/// ([`LiveBand`]): above the bytes every program of its lifetime held as it lowered and below every
/// op-local slot one of them holds. A program's plan and a slot hold their bytes only while their
/// own program runs, so a value living over other programs may use them.
pub fn plan_bundle(
    bundles: &[Vec<ProgramProbe>],
    keepable: impl Fn(PlaceId) -> Option<SynthId>,
    layout: &BundleLayout,
) -> BundlePlan {
    /// What the walk below learns of one tensor.
    struct Seen {
        bundles: BTreeSet<usize>,
        first_writes: bool,
        last_reads: bool,
        life: Lifetime,
    }
    let mut seen: BTreeMap<PlaceId, Seen> = BTreeMap::new();
    // Each program step's band: above the bytes it held, below the lowest op-local slot it holds.
    let mut bands: Vec<LiveBand> = Vec::new();
    let mut step = 0usize;
    for (b, programs) in bundles.iter().enumerate() {
        for program in programs {
            bands.push(LiveBand::of_program(
                program.held,
                LiveSlotFloor::of_program(layout, program.ops.iter().flatten().map(|&(id, _)| id)),
            ));
            for &(id, access) in program.ops.iter().flatten() {
                let s = seen.entry(id).or_insert_with(|| Seen {
                    bundles: BTreeSet::new(),
                    first_writes: access == Access::Writes,
                    last_reads: access == Access::Reads,
                    life: Lifetime {
                        start: step,
                        end: step + 1,
                    },
                });
                s.bundles.insert(b);
                s.last_reads = access == Access::Reads;
                s.life.end = step + 1;
            }
            step += 1;
        }
    }
    let shares = |binds: PinDivision| {
        let mut by_id: BTreeMap<PlaceId, Vec<&LxShare>> = BTreeMap::new();
        for program in bundles.iter().flatten() {
            for (id, share) in program.shares.of(binds) {
                by_id.entry(*id).or_default().push(share);
            }
        }
        by_id
    };
    let (own, rows_first) = (shares(PinDivision::Own), shares(PinDivision::RowsFirst));
    let slice = |id: &PlaceId, binds: PinDivision| match binds {
        PinDivision::Own => one_slice(own.get(id)?),
        PinDivision::RowsFirst => one_slice(rows_first.get(id)?),
    };
    let eligible: BTreeMap<PlaceId, (SynthId, Lifetime)> = seen
        .iter()
        .filter(|(id, s)| {
            s.bundles.len() == 1
                && s.first_writes
                && s.last_reads
                && !layout.lx_core_local(&id.to_string())
        })
        .filter_map(|(&id, s)| Some((id, (keepable(id)?, s.life))))
        .collect();
    let binds = bindings(
        bundles.iter().flatten().flat_map(|p| &p.ops),
        eligible.keys().copied(),
        |id, binds| slice(&id, binds),
    );
    let candidates: Vec<(SynthId, u64, Lifetime, PinDivision)> = eligible
        .iter()
        .filter_map(|(id, &(kept, life))| {
            let &(b, per_core) = binds.get(id)?;
            Some((kept, per_core, life, b))
        })
        .collect();
    // [`place`] keys a candidate by a number; here it is the candidate's index.
    let indexed: Vec<(u32, u64, Lifetime)> = (0u32..)
        .zip(&candidates)
        .map(|(i, &(_, per_core, life, _))| (i, per_core, life))
        .collect();
    // A value lives over its lifetime's programs, so it stays in the band they all leave it.
    let room = |i: u32| {
        let life = candidates[i as usize].2;
        bands[life.start..life.end]
            .iter()
            .fold(LiveBand::OPEN, |band, &b| band.join(b))
            .bytes()
    };
    let pins: Vec<(SynthId, LxPin)> = place(&indexed, room)
        .into_iter()
        .map(|c| {
            let (kept, _, _, binds) = candidates[c.tid as usize];
            (
                kept,
                LxPin {
                    per_core: c.per_core,
                    at: c.at,
                    binds,
                },
            )
        })
        .collect();
    let reach = pins
        .iter()
        .map(|(_, pin)| pin.at + pin_bytes(pin.per_core))
        .max()
        .unwrap_or(0);
    BundlePlan { pins, reach }
}

/// ⭐ THE DIVISION EACH KEPT VALUE BINDS — torch-spyre divides the work first and keeps a buffer only
/// where its producer and consumers already agree (`core_division`). A value binds its ops' own
/// division when they agree there (`slice(id, Own)` is one core's slice), and rows first only when
/// they agree there alone. A pin binding rows first sends every elementwise op touching it rows first
/// ([`BundleLayout::pointwise_core_local`]), so each value one of those ops touches must agree rows
/// first too, or stay in HBM — until no value moves. Each value only ever moves from its own division
/// to rows first or out, so the walk ends. Each kept value comes back with the division it binds and
/// one core's slice under it.
///
/// Keeping a value that binds its ops' own division changes no op's division, and so no op's speed:
/// at a decode step's few rows, a stick-major op taken rows first reads every stick plane in strided
/// pieces, which is what a residency that only saves bytes must never cost.
fn bindings<'a>(
    ops: impl Iterator<Item = &'a Vec<(PlaceId, Access)>> + Clone,
    eligible: impl Iterator<Item = PlaceId>,
    slice: impl Fn(PlaceId, PinDivision) -> Option<u64>,
) -> BTreeMap<PlaceId, (PinDivision, u64)> {
    let mut binds: BTreeMap<PlaceId, (PinDivision, u64)> = eligible
        .filter_map(|id| {
            [PinDivision::Own, PinDivision::RowsFirst]
                .into_iter()
                .find_map(|b| Some((id, (b, slice(id, b)?))))
        })
        .collect();
    let binding = |binds: &BTreeMap<PlaceId, (PinDivision, u64)>, id: &PlaceId| {
        binds.get(id).map(|&(b, _)| b)
    };
    loop {
        let moved: BTreeSet<PlaceId> = ops
            .clone()
            .filter(|op| {
                op.iter()
                    .any(|(id, _)| binding(&binds, id) == Some(PinDivision::RowsFirst))
            })
            .flat_map(|op| op.iter().map(|&(id, _)| id))
            .filter(|id| binding(&binds, id) == Some(PinDivision::Own))
            .collect();
        if moved.is_empty() {
            return binds;
        }
        for id in moved {
            match slice(id, PinDivision::RowsFirst) {
                Some(per_core) => binds.insert(id, (PinDivision::RowsFirst, per_core)),
                None => binds.remove(&id),
            };
        }
    }
}

/// torch-spyre's greedy placement (`GreedyLayoutSolver.plan_layout`, `greedy_solver.py`) of each
/// candidate's slice in the bytes `room` gives it. Time walks the candidates' starts and ends in
/// order; at each tick the tensors whose lifetime ends there free their bytes first, then each one
/// whose lifetime starts there takes the lowest address in its room that holds it
/// ([`free_block`]). One that finds none stays in HBM.
fn place(
    candidates: &[(u32, u64, Lifetime)],
    room: impl Fn(u32) -> std::ops::Range<u64>,
) -> Vec<Candidate> {
    let ticks: BTreeSet<usize> = candidates
        .iter()
        .flat_map(|&(_, _, l)| [l.start, l.end])
        .collect();
    // (address, pin bytes, end) of each tensor placed and still live.
    let mut live: Vec<(u64, u64, usize)> = Vec::new();
    let mut placed = Vec::new();
    for t in ticks {
        live.retain(|&(_, _, end)| end != t);
        for &(tid, per_core, _) in candidates.iter().filter(|&&(_, _, l)| l.start == t) {
            let size = pin_bytes(per_core);
            if let Some(at) = free_block(&live, size, room(tid)) {
                live.push((at, size, candidates_end(candidates, tid)));
                placed.push(Candidate { tid, per_core, at });
            }
        }
    }
    placed
}

/// The end of candidate `tid`'s lifetime.
fn candidates_end(candidates: &[(u32, u64, Lifetime)], tid: u32) -> usize {
    candidates
        .iter()
        .find(|&&(t, _, _)| t == tid)
        .map_or(0, |&(_, _, l)| l.end)
}

/// torch-spyre's `_find_free_block`, over the bytes `room` names: the address `size` bytes fit at
/// among the `live` placements — `room`'s start when no live tensor reaches into the `size` bytes
/// there, else the 128-byte boundary above every live tensor, else the first gap between them that
/// holds it.
fn free_block(live: &[(u64, u64, usize)], size: u64, room: std::ops::Range<u64>) -> Option<u64> {
    let fits = |at: u64| at >= room.start && at + size <= room.end;
    if !fits(room.start) {
        return None;
    }
    if live
        .iter()
        .all(|&(at, bytes, _)| at + bytes <= room.start || room.start + size <= at)
    {
        return Some(room.start);
    }
    let highest = live
        .iter()
        .map(|&(at, bytes, _)| at + bytes)
        .max()
        .unwrap_or(0);
    let above = highest.div_ceil(PIN_ALIGN) * PIN_ALIGN;
    if fits(above) {
        return Some(above);
    }
    let mut spans: Vec<(u64, u64)> = live
        .iter()
        .map(|&(at, bytes, _)| (at, at + bytes))
        .collect();
    spans.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (lo, hi) in spans {
        match merged.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => merged.push((lo, hi)),
        }
    }
    merged.windows(2).find_map(|w| {
        let from = w[0].1.div_ceil(PIN_ALIGN) * PIN_ALIGN;
        (w[1].0 >= from + size && fits(from)).then_some(from)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(op: &str, tensor: &str, share: LxShare) -> LxTouch {
        LxTouch {
            op: op.to_string(),
            tensor: tensor.to_string(),
            share,
        }
    }

    fn slices(bytes: u64, corners: &[u64]) -> LxShare {
        LxShare::Slices {
            bytes,
            corners: corners.to_vec(),
        }
    }

    /// Every tensor live over the whole log.
    fn all_live<'a>(names: &[&'a str]) -> BTreeMap<&'a str, Lifetime> {
        names
            .iter()
            .map(|&n| (n, Lifetime { start: 0, end: 1 }))
            .collect()
    }

    /// ⭐ torch-spyre's verdicts, one tensor each: kept when every op starts each core's slice alike
    /// (one op reading only a stick plane of it reaches less far, and the slice is sized by the
    /// furthest reach); spilled on a division mismatch, an indirect read, a trip-at-a-time walk, a
    /// pitched view, or when this function did not mint it.
    #[test]
    fn a_tensor_stays_in_lx_only_when_every_op_slices_it_alike() {
        let even = slices(128, &[0, 64, 128, 192]);
        let log = [
            touch("mul", "t10", even.clone()),
            touch("exp", "t10", slices(64, &[0, 64, 128, 192])),
            touch("mul", "t11", even.clone()),
            touch("bmm0", "t11", slices(128, &[0, 0, 0, 0])),
            touch("gather", "t12", even.clone()),
            touch("index", "t12", LxShare::Indirect),
            touch("add", "t13", even.clone()),
            touch("add_tiled", "t13", LxShare::TimeTiled),
            touch("add", "t14", even.clone()),
            touch("mul", "t15", even.clone()),
            touch("rope", "t15", LxShare::Pitched),
        ];
        let minted: BTreeSet<u32> = [10, 11, 12, 13, 15].into();
        let life = all_live(&["t10", "t11", "t12", "t13", "t14", "t15"]);
        let choice = choose(&log, &minted, &life, 1 << 20);
        assert_eq!(
            choice
                .kept
                .iter()
                .map(|c| (c.tid, c.per_core))
                .collect::<Vec<_>>(),
            [(10, 128)],
            "t10 at its furthest reach; t11 mismatched, t12 indirect, t13 tiled, t14 not minted \
             here, t15 viewed with a pitch"
        );
        assert!(
            !choice.crowded,
            "every tensor left out is left out for its slice, none for want of room"
        );
    }

    /// ⭐ A value the residency law accepts that finds no room is told apart from one left out for
    /// its slice: the plan probes the second placement only for the first ([`Residency::crowded`]).
    #[test]
    fn a_value_left_out_for_want_of_room_crowds_the_window() {
        let even = slices(128, &[0, 64, 128, 192]);
        let log = [
            touch("mul", "t10", even.clone()),
            touch("add", "t11", even.clone()),
        ];
        let minted: BTreeSet<u32> = [10, 11].into();
        let life = all_live(&["t10", "t11"]);
        let roomy = choose(&log, &minted, &life, 256);
        assert_eq!(roomy.kept.len(), 2, "room for both slices");
        assert!(!roomy.crowded, "nothing left out");
        let tight = choose(&log, &minted, &life, 128);
        assert_eq!(
            tight.kept.iter().map(|c| c.tid).collect::<Vec<_>>(),
            [10],
            "room for one slice: t10 placed first, t11 finds the window full"
        );
        assert!(tight.crowded, "t11 is left out for want of room");
    }

    /// ⭐ torch-spyre's greedy placement: tensors live at disjoint times share bytes — t3 arrives as t1
    /// leaves and takes its slot — and one that arrives with the window full stays in HBM.
    #[test]
    fn tensors_live_at_disjoint_times_share_the_window() {
        let at = |start, end| Lifetime { start, end };
        let placed = place(
            &[
                (1, 512, at(0, 2)),
                (2, 512, at(1, 3)),
                (3, 512, at(2, 4)),
                (4, 512, at(2, 3)),
            ],
            |_| 0..1024,
        );
        assert_eq!(
            placed.iter().map(|c| (c.tid, c.at)).collect::<Vec<_>>(),
            [(1, 0), (2, 512), (3, 0)],
            "t1 at 0 and t2 above it; at tick 2 t1 has left, so t3 takes 0 and t4 finds no room"
        );
    }

    /// The first gap that holds a tensor takes it, at a 128-byte boundary, once the top is full.
    #[test]
    fn a_tensor_takes_the_first_gap_that_holds_it() {
        let live = [(0, 256, 9), (512, 128, 9), (768, 256, 9)];
        assert_eq!(
            free_block(&live, 256, 0..1024),
            Some(256),
            "the gap 256..512"
        );
        assert_eq!(free_block(&live, 384, 0..1024), None, "no gap holds 384");
        assert_eq!(free_block(&[], 2048, 0..1024), None, "past the limit");
    }

    /// A value's band starts where its span's programs stop holding bytes: it takes the band's start
    /// when nothing live reaches there, the boundary above what does, and nothing when the band is
    /// empty.
    #[test]
    fn a_tensor_takes_the_lowest_free_byte_of_its_band() {
        assert_eq!(
            free_block(&[], 256, 512..1024),
            Some(512),
            "the band's start"
        );
        let live = [(512, 128, 9)];
        assert_eq!(
            free_block(&live, 256, 512..1024),
            Some(640),
            "above the live tensor"
        );
        assert_eq!(
            free_block(&live, 256, 900..1024),
            None,
            "the band holds 124 bytes"
        );
        // A program whose held top (1024) sits above its slot floor (512) leaves no band.
        let crossed = std::ops::Range {
            start: 1024,
            end: 512,
        };
        assert_eq!(free_block(&[], 128, crossed), None, "an empty band");
    }

    /// ⭐ torch-spyre's counted-loop widening: a tensor born before the walk and read inside it lives
    /// through the whole body (the next trip reads it again), a tensor the body writes keeps its own
    /// lifetime, and one read only after the walk is not widened.
    #[test]
    fn a_tensor_read_by_the_walk_lives_through_the_whole_body() {
        let ops: Vec<OpUses<'_>> = vec![
            (false, vec![("acc", false)]),
            (false, vec![("q", false)]),
            (true, vec![("q", true), ("s", false)]),
            (true, vec![("s", true), ("p", false)]),
            (true, vec![("p", true), ("acc", true), ("acc", false)]),
            (false, vec![("acc", true), ("out", false)]),
        ];
        let life = lifetimes(ops);
        let span = |n: &str| {
            let l = life[n];
            (l.start, l.end)
        };
        assert_eq!(
            span("q"),
            (1, 5),
            "q: born before the body, read in it — through its end"
        );
        assert_eq!(span("s"), (2, 4), "s: the body's own");
        assert_eq!(span("p"), (3, 5), "p: the body's own");
        assert_eq!(
            span("acc"),
            (0, 6),
            "acc: seeded before the body, carried through it"
        );
        assert_eq!(span("out"), (5, 6), "out: after the walk");
    }

    /// One program as the bundle's probe sees it: each op's tensors with how it touches them, the
    /// slices its ops hand each tensor, and the bytes it holds in `layout` as it lowers there.
    fn program(
        layout: &BundleLayout,
        ops: &[&[(u32, Access)]],
        shares: &[(u32, LxShare)],
    ) -> ProgramProbe {
        probed(layout, ops, shares, shares)
    }

    /// [`program`] whose ops hand tensors out one way under the probe binding their own division and
    /// another under the probe binding rows first.
    fn probed(
        layout: &BundleLayout,
        ops: &[&[(u32, Access)]],
        own: &[(u32, LxShare)],
        rows_first: &[(u32, LxShare)],
    ) -> ProgramProbe {
        let ids = |shares: &[(u32, LxShare)]| {
            shares
                .iter()
                .map(|(t, share)| (PlaceId::Act(*t), share.clone()))
                .collect()
        };
        ProgramProbe {
            ops: ops
                .iter()
                .map(|op| op.iter().map(|&(t, a)| (PlaceId::Act(t), a)).collect())
                .collect(),
            shares: ProbeShares {
                own: ids(own),
                rows_first: ids(rows_first),
            },
            held: layout.lx_held_over(|| ()).1,
        }
    }

    /// ⭐ THE DIVISION EACH VALUE BINDS: a norm's row (t10) that two elementwise ops write and read
    /// alike under their own division binds that division, so keeping it moves no op; a value (t11)
    /// an elementwise op writes and a row reduction reads agrees only rows first and binds it; the
    /// op writing t11 then divides rows first, so t12, which it also writes and which agrees both
    /// ways, moves to rows first with it, and t13, which agrees only under the ops' own division,
    /// stays in HBM.
    #[test]
    fn a_value_binds_its_ops_own_division_unless_only_rows_first_agrees() {
        use Access::{Reads as R, Writes as W};
        let sticks = slices(128, &[0, 64, 128, 192]);
        let rows = slices(128, &[0, 256, 512, 768]);
        let other = slices(128, &[0, 0, 0, 0]);
        let layout = BundleLayout::default();
        let decode = probed(
            &layout,
            &[&[(10, W)], &[(10, R)]],
            &[(10, sticks.clone()), (10, sticks.clone())],
            &[(10, rows.clone()), (10, rows.clone())],
        );
        let prefill = probed(
            &layout,
            &[
                &[(11, W), (12, W), (13, W)],
                &[(11, R)],
                &[(12, R)],
                &[(13, R)],
            ],
            &[
                (11, sticks.clone()),
                (12, sticks.clone()),
                (13, sticks.clone()),
                (11, rows.clone()),
                (12, sticks.clone()),
                (13, sticks.clone()),
            ],
            &[
                (11, rows.clone()),
                (12, rows.clone()),
                (13, rows.clone()),
                (11, rows.clone()),
                (12, rows.clone()),
                (13, other.clone()),
            ],
        );
        let keepable = |id: PlaceId| match id {
            PlaceId::Act(t) => Some(SynthId::Act(t)),
            _ => None,
        };
        let plan = plan_bundle(&[vec![decode, prefill]], keepable, &layout);
        assert_eq!(
            plan.pins
                .iter()
                .map(|&(id, pin)| (id, pin.binds))
                .collect::<Vec<_>>(),
            [
                (SynthId::Act(10), PinDivision::Own),
                (SynthId::Act(11), PinDivision::RowsFirst),
                (SynthId::Act(12), PinDivision::RowsFirst),
            ],
            "t10 keeps its ops' own division, t11 binds rows first, t12 follows its writer rows \
             first, t13 agrees only under its ops' own division and stays in HBM"
        );
    }

    /// ⭐ THE BUNDLE'S VERDICTS, one value each: kept when its first op writes it, its last op reads
    /// it, one bundle touches it and every op slices it alike — across programs, or inside one
    /// program whose own plan never saw it; left in HBM when it is not keepable (a collective's
    /// operand, or no intermediate the bundle places), touched by a second bundle, read before it is
    /// written (a value one layer hands the next), written last (read by the host or a later bundle),
    /// sliced two ways; and never planned twice when it is core-local already.
    #[test]
    fn a_value_stays_in_lx_only_when_it_lives_and_dies_in_one_bundle() {
        use Access::{Reads as R, Writes as W};
        let even = slices(128, &[0, 64, 128, 192]);
        // t9 is core-local already: its program's own form put it in LX, so every program after
        // holds its bytes.
        let layout = BundleLayout::default();
        layout.synth_lx_core_local(9u32, 128);
        let body = vec![
            program(
                &layout,
                &[&[(1, R), (2, W)], &[(3, W), (4, W), (5, W), (6, W), (7, W)]],
                &[
                    (2, even.clone()),
                    (3, even.clone()),
                    (4, even.clone()),
                    (5, even.clone()),
                    (6, even.clone()),
                    (7, even.clone()),
                ],
            ),
            program(
                &layout,
                &[&[(2, R), (3, R), (4, R), (5, R), (6, R), (7, R), (1, W)]],
                &[
                    (2, even.clone()),
                    (3, even.clone()),
                    (4, even.clone()),
                    (5, slices(128, &[0, 0, 0, 0])),
                    (6, even.clone()),
                    (7, even.clone()),
                ],
            ),
            program(
                &layout,
                &[&[(8, W), (9, W)], &[(8, R), (9, R)]],
                &[(8, even.clone()), (9, even.clone())],
            ),
        ];
        let suffix = vec![program(&layout, &[&[(4, R)]], &[(4, even.clone())])];
        // t3 is a collective's operand and t7 no intermediate: neither is keepable.
        let keepable = |id: PlaceId| match id {
            PlaceId::Act(t) if [1, 2, 4, 5, 6, 8, 9].contains(&t) => Some(SynthId::Act(t)),
            _ => None,
        };
        let plan = plan_bundle(&[body, suffix], keepable, &layout);
        assert_eq!(
            plan.pins
                .iter()
                .map(|&(id, pin)| (id, pin.per_core))
                .collect::<Vec<_>>(),
            [
                (SynthId::Act(2), 128),
                (SynthId::Act(6), 128),
                (SynthId::Act(8), 128)
            ],
            "t2 and t6 kept across programs, t8 inside its one program; t1 read before it is \
             written, t3 and t7 not keepable, t4 read by a second bundle, t5 sliced two ways, t9 \
             core-local already"
        );
        assert_eq!(
            plan.reach,
            crate::placement::LX_PIN_BASE + 128 + 256,
            "above t9's 128 bytes, which every program holds, t2 and t6 live together, one slot \
             each; t8 is born after both die and takes t2's"
        );
    }
}
