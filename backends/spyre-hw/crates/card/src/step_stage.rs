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
//! * **A slot is pinned on every card.** Its buffer is mapped into each card's IOMMU once, when
//!   the slot is made or grows ([`PinnedSlot`]), and each card's refill sends its runs from it by
//!   iova: no transfer pins, copies or shadows a step's bytes.
//!
//! A slot is rewritten only after every card's last send out of it has executed (each card's
//! latch, recorded by its refill the moment the sends are enqueued). The pipelined loop queues a
//! step's sends behind the previous step's running compute, so with two slots the slot a step
//! takes was last read by the step before the previous one, whose sends ran at that step's start.

use std::num::NonZeroUsize;
use std::sync::Arc;

use crate::pinned::{WorldPinned, world_pinned};
use crate::runtime::{CardRuntime, HwError, ReadSignal};
use crate::superdsc_exec::{SegIdx, StepPlaced};
use flex_rs::iommu::PfIommuMapper;
use flex_rs::pinned_host::Pinned;
use ktir_superdsc::collective::{PerRank, Rank, Tp};
use scratchy_target_spyre::bundle_code::{self as bundle, FlitOffset};
use scratchy_target_spyre::forward_tape::CardTable;
use scratchy_target_spyre::host_buf::relend;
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
    /// IEEE-f16 bytes, re-encoded to SEN169.
    F16(&'b [u8]),
    /// Bytes that are already the device's (int32 index entries): copied verbatim.
    Raw(&'b [u8]),
    /// An index table in the device's own words, laid down by its law
    /// ([`scratchy_target_spyre::forward_tape::WordTable`]): verbatim, as [`Self::Raw`] is.
    Index(&'b dyn scratchy_target_spyre::forward_tape::WordTable),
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
            StepSource::F16(b) | StepSource::Raw(b) => b.len() as u64,
            StepSource::Index(t) => t.byte_len() as u64,
            StepSource::Words(w) => w.len() as u64 * 4,
        }
    }

    /// Whether the bind is the device's bytes verbatim (an index or a seed) rather than fp16.
    pub(crate) fn is_raw(&self) -> bool {
        matches!(
            self,
            StepSource::Raw(_) | StepSource::Index(_) | StepSource::Words(_)
        )
    }

    /// Lay the bytes into `dst`, which is exactly [`Self::len`] long — a table's rows through
    /// `row`, the pack's own row scratch.
    fn write(&self, dst: &mut [u8], row: &mut Vec<sen_convert::SenF16>) {
        match self {
            StepSource::Table(t) => scratchy_target_spyre::forward_tape::fill_card(*t, dst, row),
            StepSource::F16(b) => sen_convert::ieee_to_sen_bytes(b, dst),
            StepSource::Raw(b) => dst.copy_from_slice(b),
            StepSource::Index(t) => t.write(dst),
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

/// ⭐ WHERE A PACK'S BYTES LIVE — a buffer the pack only ever REPLACES with a larger zeroed one,
/// never resizes in place: a step's bytes are all written after its slot grows, so nothing is
/// carried across a growth, and a pinned buffer is never moved under its pins.
pub trait SlotStore {
    /// Why a larger buffer could not be made.
    type Error;
    /// The buffer's bytes.
    fn bytes(&self) -> &[u8];
    /// The buffer's bytes, for the pack to write.
    fn bytes_mut(&mut self) -> &mut [u8];
    /// Replace the buffer with a zeroed one of `len` bytes.
    fn regrow(&mut self, len: NonZeroUsize) -> Result<(), Self::Error>;
}

/// The bytes a slot starts with: one host page, the least a pin maps.
const ONE_PAGE: NonZeroUsize =
    match NonZeroUsize::new(scratchy_spyre_bundle::HOST_PAGE_BYTES as usize) {
        Some(p) => p,
        None => unreachable!(),
    };

/// ⭐ THE STAGE'S SLOT — its bytes pinned on every card of the world ([`WorldPinned`]), and the
/// cards' mappers it pins a grown buffer through. A growth makes the larger buffer and pins it
/// on every card before the old one is dropped, so the slot is pinned on every card at every
/// moment it exists.
pub struct PinnedSlot<'a, T: Tp> {
    bytes: WorldPinned<'a, T>,
    mappers: PerRank<T, Arc<PfIommuMapper<'a>>>,
}

impl<'a, T: Tp> PinnedSlot<'a, T> {
    /// A one-page slot pinned on the card each mapper maps for, rank by rank.
    pub(crate) fn on(mappers: PerRank<T, Arc<PfIommuMapper<'a>>>) -> Result<Self, HwError> {
        Ok(Self {
            bytes: world_pinned(ONE_PAGE, &mappers)?,
            mappers,
        })
    }
}

impl<T: Tp> SlotStore for PinnedSlot<'_, T> {
    type Error = HwError;
    fn bytes(&self) -> &[u8] {
        self.bytes.bytes()
    }
    fn bytes_mut(&mut self) -> &mut [u8] {
        self.bytes.bytes_mut()
    }
    fn regrow(&mut self, len: NonZeroUsize) -> Result<(), HwError> {
        // The new buffer is pinned on every card before the assignment drops the old one (its
        // pins, then its pages): no card's pin is ever missing.
        self.bytes = world_pinned(len, &self.mappers)?;
        Ok(())
    }
}

/// A plain host buffer as a slot — the store the pack's layout is tested on without a card.
#[cfg(test)]
impl SlotStore for scratchy_target_spyre::host_buf::HostBuf {
    type Error = scratchy_target_spyre::host_buf::HostBufError;
    fn bytes(&self) -> &[u8] {
        self
    }
    fn bytes_mut(&mut self) -> &mut [u8] {
        self
    }
    fn regrow(&mut self, len: NonZeroUsize) -> Result<(), Self::Error> {
        *self = Self::zeroed(len.get())?;
        Ok(())
    }
}

/// ⭐ ONE CARD'S HOLD ON A SLOT — the rank whose card it is, and that card's latch on its last
/// send out of the slot (`None` once the slot is quiet, until the card sends from it again). The
/// rank travels with the latch, so a card's refill lends its own card's pin of the slot
/// ([`StepView::lend`]) with nothing looked up.
pub struct SlotCard<T: Tp> {
    rank: Rank<T>,
    latch: Option<ReadSignal>,
}

impl<T: Tp> SlotCard<T> {
    /// Rank `rank`'s hold, with nothing sent.
    pub(crate) fn new(rank: Rank<T>) -> Self {
        Self { rank, latch: None }
    }

    /// The rank whose card this is.
    pub(crate) fn rank(&self) -> Rank<T> {
        self.rank
    }

    /// The card's latest send out of the slot: its latch is the one the slot's quiet point
    /// waits, since the card's stream retires its transfers in order.
    pub(crate) fn record(&mut self, latch: ReadSignal) {
        self.latch = Some(latch);
    }
}

/// ⭐ A PACKED STEP, AS EVERY CARD READS IT — the slot and the runs that name its bytes.
pub struct StepView<'s, T: Tp, S> {
    slot: &'s S,
    runs: &'s [StagedRun<T>],
}

impl<T: Tp, S> Clone for StepView<'_, T, S> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: Tp, S> Copy for StepView<'_, T, S> {}

/// A packed step of the world's stage, as its cards' refills read it.
pub type StagedStep<'s, 'a, T> = StepView<'s, T, PinnedSlot<'a, T>>;

impl<'s, 'a, T: Tp> StepView<'s, T, PinnedSlot<'a, T>> {
    /// `len` bytes of the slot from `from`, with their iova on `card`'s card — a run's, or a piece
    /// of one.
    pub(crate) fn lend(&self, card: &SlotCard<T>, from: usize, len: usize) -> Pinned<'s> {
        self.slot
            .bytes
            .lend_with(|pins| pins.get(card.rank()), from..from + len)
    }
}

impl<'s, T: Tp, S: SlotStore> StepView<'s, T, S> {
    /// `len` bytes of the slot from `from` — a run's, or a merge of runs laid end to end.
    #[cfg(test)]
    pub(crate) fn bytes(&self, from: usize, len: u64) -> &'s [u8] {
        &self.slot.bytes()[from..from + len as usize]
    }
}

impl<'s, T: Tp, S> StepView<'s, T, S> {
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
}

/// ⭐ ONE SLOT BEING PACKED — the step's runs, laid end to end in the slot's store `S`, and the
/// row a table is written through: both kept across steps, so a step packs into what the steps
/// before it grew.
pub struct StepPack<T: Tp, S> {
    slot: S,
    end: usize,
    runs: Vec<StagedRun<T>>,
    row: Vec<sen_convert::SenF16>,
    /// The bind buffer [`Self::pack`] gathers a step in — empty between steps, its items' borrow
    /// re-lent to each step's ([`relend`]).
    binds: Vec<(StepPlaced<'static>, Seat<T>)>,
}

impl<T: Tp, S: SlotStore> StepPack<T, S> {
    /// A pack over `slot` — made only where its sends' reads are waited before it is rewritten or
    /// dropped: the stage's two slots (rewritten only through [`StepStage::quiet`]), and the one
    /// pack a one-kernel run owns through its stream's wait
    /// ([`crate::superdsc_exec::Executor::run_prefix_only`]). A card's DMA reads the slot's
    /// bytes when the card plays them, and a growth replaces them, so no other holder of a pack
    /// is expressible outside this crate.
    pub(crate) fn new(slot: S) -> Self {
        Self {
            slot,
            end: 0,
            runs: Vec::new(),
            row: Vec::new(),
            binds: Vec::new(),
        }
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
    /// The step is measured before a byte is written — its runs' footprints, summed — and a slot
    /// too small for it is replaced by one that holds it ([`SlotStore::regrow`]; born zeros, so
    /// only the bytes written fault a page): the stage costs the largest step's inputs and no
    /// more, and the slot never moves while it holds a step.
    ///
    /// The call is the whole step: the slot's previous step goes first, so a view is always one
    /// step's binds in that one order.
    ///
    /// The binds gather in the buffer the steps before this one grew ([`relend`]), handed back
    /// empty, so a step's pack allocates nothing once a step as wide has been packed.
    pub fn pack<'b>(
        &mut self,
        binds: impl IntoIterator<Item = (StepPlaced<'b>, Seat<T>)>,
    ) -> Result<(), S::Error> {
        self.end = 0;
        self.runs.clear();
        let mut lent: Vec<(StepPlaced<'b>, Seat<T>)> = relend(std::mem::take(&mut self.binds));
        lent.extend(binds);
        lent.sort_by_key(|(placed, _)| placed.lands_at());
        let need: u64 = lent
            .iter()
            .map(|(placed, _)| {
                let (lo, hi) = placed.run();
                hi - lo
            })
            .sum();
        if let Some(len) =
            NonZeroUsize::new(need as usize).filter(|n| n.get() > self.slot.bytes().len())
        {
            self.slot.regrow(len)?;
        }
        for (placed, seat) in lent.drain(..) {
            self.put(placed, seat);
        }
        self.binds = relend(lent);
        Ok(())
    }

    /// One bind's bytes at the end of the slot, then the flit pad's zeros — inside the slot,
    /// which [`Self::pack`] sized to the step.
    fn put(&mut self, placed: StepPlaced<'_>, seat: Seat<T>) {
        let (lo, hi) = placed.run();
        let (id, seg, at, src) = placed.into_parts();
        let len = src.len();
        let span = hi - lo;
        let need = self.end + span as usize;
        let dst = &mut self.slot.bytes_mut()[self.end..need];
        let (bind, pad) = dst.split_at_mut(len as usize);
        src.write(bind, &mut self.row);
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
    }

    /// The packed step, as every card's refill reads it.
    pub fn view(&self) -> StepView<'_, T, S> {
        StepView {
            slot: &self.slot,
            runs: &self.runs,
        }
    }

    /// The bytes this step packed.
    pub fn packed_bytes(&self) -> usize {
        self.end
    }
}

/// A pack of the world's stage: its slot pinned on every card.
pub type StagePack<'a, T> = StepPack<T, PinnedSlot<'a, T>>;

/// One slot: a step's packed inputs, and each card's hold on them. Reached only through
/// [`StepStage::quiet`], so its fields are open to the crate.
pub struct StageSlot<'a, T: Tp> {
    pub(crate) pack: StagePack<'a, T>,
    pub(crate) cards: PerRank<T, SlotCard<T>>,
}

/// ⭐ THE WORLD'S STEP STAGE — [`SLOTS`] slots every session of the world packs its steps into in
/// turn. Held by the one submitter and lent to each submit by `&mut`, so no two steps pack at once
/// by the borrow alone.
///
/// The stage outlives every send out of it by its holder's law: it lives as long as the loaded
/// model, the process's life, and the cards' teardown drains their streams.
pub struct StepStage<'a, T: Tp> {
    slots: [StageSlot<'a, T>; SLOTS],
    next: usize,
}

impl<'a, T: Tp> StepStage<'a, T> {
    /// The stage over the world's cards, each slot pinned on every card.
    pub fn new(cards: &PerRank<T, CardRuntime<'a, T>>) -> Result<Self, HwError> {
        let slot = || -> Result<StageSlot<'a, T>, HwError> {
            Ok(StageSlot {
                pack: StepPack::new(PinnedSlot::on(cards.map(|_, c| c.mapper().clone()))?),
                cards: PerRank::from_fn(SlotCard::new),
            })
        };
        Ok(Self {
            slots: [slot()?, slot()?],
            next: 0,
        })
    }

    /// ⭐ THE SLOT THE NEXT STEP PACKS INTO, QUIET — `park` waits each card's last send out of it
    /// (the card's own latch, with the card's stream as its escape), and only then does the slot's
    /// pack exist for writing: a pack is unreachable while a card may still be reading its bytes.
    /// The turn passes to the other slot here. Hands back the slot: its pack, and the cards'
    /// holds the step's refills record into.
    pub(crate) fn quiet(
        &mut self,
        mut park: impl FnMut(Rank<T>, &ReadSignal) -> anyhow::Result<()>,
    ) -> anyhow::Result<&mut StageSlot<'a, T>> {
        let i = self.next;
        self.next = (i + 1) % SLOTS;
        let slot = &mut self.slots[i];
        for card in slot.cards.values_mut() {
            if let Some(sig) = card.latch.take() {
                park(card.rank, &sig)?;
            }
        }
        Ok(slot)
    }
}
