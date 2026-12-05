// SPDX-License-Identifier: Apache-2.0
//! ⭐ ONE STEP'S HOST INPUTS — A VALUE WHOSE SCOPE IS ITS SEND.
//!
//! A step's binds (the host kernels' tables, the constants, the index tables, the chain's seeds)
//! are written once, for the whole world, into one slot of a [`StepStage`], and every card's
//! refill sends its runs straight out of that slot to its own placement of the activation
//! segment. Nothing a step binds outlives the step that sent it:
//!
//! * **The world converts once.** Every card stages the same activations (the forward is SPMD),
//!   so a bind is converted into the slot once and each card's DMA reads the same bytes. Only a
//!   chain seed differs per card ([`Seat::Own`]): each card's own vocabulary block.
//! * **A step sends exactly what it bound.** The forward tape stages every host input of its
//!   program on every launch, and the one input it leaves alone (a stable seating's chain sticks)
//!   is the card's own write, which a re-send of an older bind would overwrite. So there is no
//!   bind to carry from one step to the next, and a source no step bound is refused at the step
//!   door by name.
//! * **The slots are the world's, not a session's.** Every session of the world packs into the
//!   same [`SLOTS`] slots in turn, so the stage holds at most that many steps' inputs however many
//!   sessions the serve has exercised.
//!
//! A slot is rewritten only after every card's last send out of it has executed (each card's
//! latch, recorded by its refill the moment the sends are enqueued). The pipelined loop queues a
//! step's sends behind the previous step's running compute, so with two slots the slot a step
//! takes was last read by the step before the previous one, whose sends ran at that step's start.

use crate::runtime::ReadSignal;
use crate::superdsc_exec::{SegIdx, StepPlaced};
use ktir_superdsc::collective::{PerRank, Rank, Tp};
use scratchy_target_spyre::bundle_code::{self as bundle, FlitOffset};
use scratchy_target_spyre::forward_tape::CardTable;
use scratchy_target_spyre::host_buf::{HostBuf, HostBufError};
use scratchy_target_spyre::sen_convert;

/// How many steps the stage holds at once: the one being packed, and the one before it, whose
/// sends may still be queued behind the running step.
pub const SLOTS: usize = 2;

/// Which cards send a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seat<T: Tp> {
    /// Every card of the world: the bytes are the same on all of them.
    Every,
    /// Only the card playing this rank ([`crate::superdsc_exec::Executor::tp_identity`]; `None`
    /// is the lone card of a world of one).
    Own(Option<Rank<T>>),
}

/// How a bind's source becomes the card's bytes — the one encoder every channel's bind uses.
#[derive(Clone, Copy)]
pub enum StepSource<'b> {
    /// A host kernel's table, written in the card's own fp16 at its card layout.
    Table(&'b dyn CardTable),
    /// f32 values, narrowed to SEN169.
    F32(&'b [f32]),
    /// IEEE-f16 bytes, re-encoded to SEN169.
    F16(&'b [u8]),
    /// Bytes that are already the device's (int32 index entries): copied verbatim.
    Raw(&'b [u8]),
    /// 32-bit words that are already the device's (a chain seed), laid out little-endian.
    Words(&'b [u32]),
}

impl StepSource<'_> {
    /// The bytes the bind lays down.
    pub(crate) fn len(&self) -> u64 {
        match self {
            StepSource::Table(t) => {
                scratchy_target_spyre::forward_tape::card_elems(t.layout()) as u64 * 2
            }
            StepSource::F32(v) => v.len() as u64 * 2,
            StepSource::F16(b) | StepSource::Raw(b) => b.len() as u64,
            StepSource::Words(w) => w.len() as u64 * 4,
        }
    }

    /// Whether the bind is the device's bytes verbatim (an index or a seed) rather than fp16.
    pub(crate) fn is_raw(&self) -> bool {
        matches!(self, StepSource::Raw(_) | StepSource::Words(_))
    }

    /// Lay the bytes into `dst`, which is exactly [`Self::len`] long.
    fn write(&self, dst: &mut [u8]) {
        match self {
            StepSource::Table(t) => scratchy_target_spyre::forward_tape::fill_card(*t, dst),
            StepSource::F32(v) => sen_convert::f32_to_sen_bytes(v, dst),
            StepSource::F16(b) => sen_convert::ieee_to_sen_bytes(b, dst),
            StepSource::Raw(b) => dst.copy_from_slice(b),
            StepSource::Words(w) => {
                for (d, w) in dst.as_chunks_mut::<4>().0.iter_mut().zip(w.iter()) {
                    *d = w.to_le_bytes();
                }
            }
        }
    }
}

/// ⭐ ONE BIND OF A STEP, PLACED — where its bytes sit in the slot and where they land on the card.
/// The run is the bind's flit footprint ([`crate::superdsc_exec::flit_run`]) on both sides: the
/// bytes past the bind's own length are zeros in the slot, as they are on the device.
#[derive(Clone, Copy, Debug)]
pub struct StagedRun<T: Tp> {
    pub(crate) id: bundle::PlaceId,
    pub(crate) seg: SegIdx,
    /// The placement's own offset in its segment.
    pub(crate) at: FlitOffset,
    /// Where the run's bytes begin in the slot.
    pub(crate) from: usize,
    /// The run's length, flit-rounded, on both sides.
    pub(crate) len: u64,
    pub(crate) raw: bool,
    pub(crate) seat: Seat<T>,
}

/// ⭐ A PACKED STEP, AS EVERY CARD READS IT — the slot's bytes and the runs that name them.
#[derive(Clone, Copy)]
pub struct StepView<'s, T: Tp> {
    bytes: &'s [u8],
    runs: &'s [StagedRun<T>],
}

impl<'s, T: Tp> StepView<'s, T> {
    /// A step that binds nothing (a selftest launch over the boot-staged inputs alone).
    pub const EMPTY: StepView<'static, T> = StepView {
        bytes: &[],
        runs: &[],
    };

    /// Whether this step binds `id` on the card playing `me`.
    pub(crate) fn binds(&self, id: &bundle::PlaceId, me: Option<Rank<T>>) -> bool {
        self.runs_for(me).any(|r| r.id == *id)
    }

    /// The runs the card playing `me` sends.
    pub(crate) fn runs_for(
        &self,
        me: Option<Rank<T>>,
    ) -> impl Iterator<Item = &'s StagedRun<T>> + 's {
        self.runs
            .iter()
            .filter(move |r| matches!(r.seat, Seat::Every) || r.seat == Seat::Own(me))
    }

    /// `len` bytes of the slot from `from` — a run's, or a merge of runs laid end to end.
    pub(crate) fn bytes(&self, from: usize, len: u64) -> &'s [u8] {
        &self.bytes[from..from + len as usize]
    }
}

/// ⭐ ONE SLOT BEING PACKED — the step's runs, laid end to end in the slot's mapping.
pub struct StepPack<T: Tp> {
    bytes: HostBuf,
    end: usize,
    runs: Vec<StagedRun<T>>,
}

impl<T: Tp> StepPack<T> {
    /// An empty pack — made only where its sends' reads are waited before it is rewritten or
    /// dropped: the stage's two slots (rewritten only through [`StepStage::quiet`]), and the one
    /// pack a one-kernel run owns through its stream's wait
    /// ([`crate::superdsc_exec::Executor::run_prefix_only`]). A card's DMA reads the pack's
    /// mapping when the card plays it, and a rewrite can move that mapping, so no other holder
    /// of a pack is expressible outside this crate.
    pub(crate) fn new() -> Self {
        Self {
            bytes: HostBuf::empty(),
            end: 0,
            runs: Vec::new(),
        }
    }

    /// Start a new step in this slot: the runs of the step it last held are gone.
    fn clear(&mut self) {
        self.end = 0;
        self.runs.clear();
    }

    /// ⭐ PACK THE STEP — every bind of the step, laid into the slot IN THE ORDER THEY LAND ON THE
    /// CARD (segment, then placement offset), each sent to its placement by the cards its seat
    /// names. Binds that sit end to end on the card then sit end to end in the slot, so the
    /// refill sends them as one transfer: the slot is the step's image of the device's
    /// placements, holding only what the step binds.
    ///
    /// Each bind arrives measured against its placement
    /// ([`crate::superdsc_exec::Executor::place_step`], its one constructor), so nothing here
    /// re-checks it. A second bind of the same id on the same seat in one step replaces the first,
    /// as a later bind always has: the order is stable, so the step sends the last bytes bound.
    ///
    /// The slot's mapping grows to hold the step (born zeros: only the bytes written fault a
    /// page), so the stage costs the largest step's inputs and no more.
    ///
    /// The call is the whole step: the slot's previous step goes first, so a view is always one
    /// step's binds in that one order.
    pub fn pack(&mut self, mut binds: Vec<(StepPlaced<'_>, Seat<T>)>) -> Result<(), HostBufError> {
        self.clear();
        binds.sort_by_key(|(placed, _)| placed.lands_at());
        for (placed, seat) in binds {
            self.put(placed, seat)?;
        }
        Ok(())
    }

    /// One bind's bytes at the end of the slot, then the flit pad's zeros.
    fn put(&mut self, placed: StepPlaced<'_>, seat: Seat<T>) -> Result<(), HostBufError> {
        let (id, seg, at, src) = placed.into_parts();
        let len = src.len();
        let (lo, hi) = crate::superdsc_exec::flit_run(at, len);
        let span = hi - lo;
        let need = self.end + span as usize;
        if need > self.bytes.len() {
            self.bytes.resize(need)?;
        }
        let dst = &mut self.bytes[self.end..need];
        let (bind, pad) = dst.split_at_mut(len as usize);
        src.write(bind);
        pad.fill(0);
        self.runs.retain(|r| !(r.id == id && r.seat == seat));
        self.runs.push(StagedRun {
            id,
            seg,
            at,
            from: self.end,
            len: span,
            raw: src.is_raw(),
            seat,
        });
        self.end = need;
        Ok(())
    }

    /// The packed step, as every card's refill reads it.
    pub fn view(&self) -> StepView<'_, T> {
        StepView {
            bytes: &self.bytes,
            runs: &self.runs,
        }
    }

    /// The bytes this step packed.
    pub fn packed_bytes(&self) -> usize {
        self.end
    }
}

/// Each card's latch on its last send out of one slot — the slot is quiet once every one has
/// fired. `None` for a card that has sent nothing from it since it was last quiet.
pub type SlotReaders<T> = PerRank<T, Option<ReadSignal>>;

/// One slot: a step's packed inputs, and each card's last send out of them.
pub struct StageSlot<T: Tp> {
    pack: StepPack<T>,
    readers: SlotReaders<T>,
}

/// ⭐ THE WORLD'S STEP STAGE — [`SLOTS`] slots every session of the world packs its steps into in
/// turn. Held by the one submitter and lent to each submit by `&mut`, so no two steps pack at once
/// by the borrow alone.
pub struct StepStage<T: Tp> {
    slots: [StageSlot<T>; SLOTS],
    next: usize,
}

impl<T: Tp> Default for StepStage<T> {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| StageSlot {
                pack: StepPack::new(),
                readers: PerRank::from_fn(|_| None),
            }),
            next: 0,
        }
    }
}

impl<T: Tp> StepStage<T> {
    /// ⭐ THE SLOT THE NEXT STEP PACKS INTO, QUIET — `park` waits each card's last send out of it
    /// (the card's own latch, with the card's stream as its escape), and only then does the slot's
    /// pack exist for writing: a pack is unreachable while a card may still be reading its bytes.
    /// The turn passes to the other slot here. Hands back the pack and the readers the step's
    /// refills record into.
    pub(crate) fn quiet(
        &mut self,
        mut park: impl FnMut(Rank<T>, &ReadSignal) -> anyhow::Result<()>,
    ) -> anyhow::Result<(&mut StepPack<T>, &mut SlotReaders<T>)> {
        let i = self.next;
        self.next = (i + 1) % SLOTS;
        let StageSlot { pack, readers } = &mut self.slots[i];
        for (r, reader) in readers.iter_mut() {
            if let Some(sig) = reader.take() {
                park(r, &sig)?;
            }
        }
        Ok((pack, readers))
    }
}
