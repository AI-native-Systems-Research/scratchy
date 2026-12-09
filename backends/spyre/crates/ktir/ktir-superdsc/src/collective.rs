// SPDX-License-Identifier: Apache-2.0
//! THE COLLECTIVE PLAN — tensor parallelism's control-block pipeline, as baked data.
//!
//! The shared analysis (`scratchy_subtile::tensor_parallel::shard`) decides WHERE the forward's
//! collectives are. This module is how a spyre bundle EXECUTES them, entirely in the compute
//! stream: each collective's consume is a launch group of its own, preceded by p2p sends of this
//! rank's operand into its exchange's peers' receive windows and a wait on the write-done counters
//! their sends increment ([`Exchange`]): every peer for an all-gather, every peer for a
//! reduce-scatter (its send to peer `p` moving `p`'s column block of the operand,
//! [`TpConsume::send_fragment`]), one partner per round for an all-reduce (spyre-comms'
//! `AllReduce_PairwisePow2`, `log2(W)` consume groups per all-reduce). No host step sits between
//! a producer, its collective and its consumer.
//!
//! ⭐ ONE PROTOCOL FOR EVERY WORLD. Nothing here names a world size: a world of `W` ranks is the
//! same law over `W` senders. Every receive window holds one block per SENDING rank, at the
//! sender's rank — the same block on every card — so rank `s`'s fragment lands at block `s` of
//! every peer's window, and a consume reads block `s` for rank `s`'s share.
//!
//! Everything here is a BAKE-TIME constant. The one fact bound at load is which physical card each
//! rank is, which this plan never names: the window lives at the same place on every card (the
//! allocator's region layout is card-symmetric), so a rank addresses a peer's window by its OWN
//! window's placement and no address is ever exchanged.
//!
//! The protocol is #1007 §3's, and every law there that a value can break is a type here:
//! - a world fits the card's write-done sids or [`Tp::CHECKED`] does not compile;
//! - a rank is minted by its world ([`ranks`]), so it is in range, and its world is its
//!   type ([`Rank<T>`]): a rank and a world are never passed apart;
//! - a send moves a [`Payload`] (a whole number of flits) as a run of messages, each within the
//!   RDMA message cap ([`WireBytes`], [`Payload::messages`]); an operand is cut at bake into runs
//!   of whole stick columns — the only contiguous slices of a stick-major tensor ([`fragments`]);
//! - the receive window is ONE `(segment, offset, size)` triple ([`RecvWindow`]), flit-aligned, in
//!   the weight segment: [`WINDOW_CUTS`] cuts, each one block per rank, each block tiled by fixed
//!   landing slots ([`LandingSlot`]);
//! - a message lands where its sid's `XSEG` entry points and nowhere else (an F-send's own word
//!   decides nothing — measured, #1009 E8a), so every landing slot has its OWN sid per sending rank
//!   ([`Sid::of`]), each entry programmed once at link: a bounded, static budget per rank, never
//!   one per collective (a forward holds more collectives than the card has sids). A world of `W`
//!   splits the card's sids `W` ways ([`Tp::MESSAGES_PER_CUT`]);
//! - a bundle's control blocks are derived from its own launch groups by ONE function (the bundle
//!   crate's `collective::cb_pipeline`, which needs the launch group and so lives above this leaf):
//!   a consume group is `sends, waits, launch`, so a wait can never queue ahead of its own sends
//!   (the symmetric deadlock: every rank waiting, none sending) and every message has one wait.
//!
//! ⭐ THE VALUES LIVE IN THIS LEAF because the emitter marks a consume on its [`EmittedOp`]
//! (`crate::emit::EmittedOp::tp_consume`) before any launch group exists, and the bundle crate
//! sits above this one; the bundle re-exports every name here.
//!
//! [`EmittedOp`]: crate::emit::EmittedOp

pub use scratchy_tp_world::{
    Build, PairwiseRound, PerRank, Rank, TpWorld, World, pairwise_rounds, ranks,
};

use crate::superdsc_opspec::{DataFormat, Fp16};

/// The widest single p2p message, in bytes — the vendor's per-message RDMA window
/// (`pf_runtime_scheduler.cpp:50`'s `P2P_RDMA_WINDOW_SIZE`, flex-rs
/// `scheduler::P2P_RDMA_WINDOW_SIZE`, which the target crate pins equal): one F-send moves at most
/// this many bytes, and a longer send is a run of messages. The value is READ
/// from the baked generation's table (the vendor's per-message RDMA window,
/// under its citation there).
pub const RDMA_MESSAGE_CAP_BYTES: u64 =
    <ktir_core::ddl_binds::Baked as ktir_core::ddl_binds::DeviceGen>::RDMA_MESSAGE_CAP_BYTES;

/// One flit, the unit every CB address and length field counts in (flex-rs
/// `control_block_wire::Flits::BYTES`, which the target crate pins equal) —
/// READ from the baked generation's table (senlib's `FLIT_SHIFT` = 7 and the
/// vendor's `STICK_BYTESIZE` = 128, under its citation).
pub const FLIT_BYTES: u64 =
    <ktir_core::ddl_binds::Baked as ktir_core::ddl_binds::DeviceGen>::FLIT_BYTES;

/// How many write-done sids a card has — READ from the baked generation's
/// table (`<Baked as DeviceGen>::MAX_SIDS`, senlib's
/// `BASE_ADDR_TABLE_ENTRIES` = 64, under its citation).
pub const MAX_SIDS: u32 =
    <ktir_core::ddl_binds::Baked as ktir_core::ddl_binds::DeviceGen>::MAX_SIDS;

/// The elements of one fp16 stick.
pub const STICK_ELEMS: u32 = <Fp16 as DataFormat>::ELEMS_PER_STICK;

/// The bytes one fp16 STICK holds — one flit. A `[rows, cols]` tensor is laid out stick-major
/// (`(j / stick) · (rows · stick) + i · stick + j % stick`), so ONE STICK COLUMN — every row's
/// elements `[k · stick, (k + 1) · stick)` — is `rows · STICK_BYTES` contiguous bytes, and a run of
/// whole stick columns is the only slice of a tensor that is one contiguous transfer.
pub const STICK_BYTES: u64 = FLIT_BYTES;

const _: () = assert!(
    STICK_ELEMS as u64 * <Fp16 as DataFormat>::WORD_LENGTH as u64 == STICK_BYTES,
    "one fp16 stick is one flit"
);

/// The widest world a card's write-done sids can carry: every rank's sends need at least one
/// landing slot per window cut, each its own sid.
pub const MAX_WORLD: u32 = MAX_SIDS / WINDOW_CUTS as u32;

const _: () = assert!(
    MAX_WORLD == crate::reserved_tids::TP_MAX_WORLD,
    "the window's reserved block tids cover exactly the widest world the sids carry"
);

/// The widest world a card's sids carry ([`MAX_WORLD`] ranks), as its world type.
pub type WidestWorld = TpWorld<{ MAX_WORLD as usize }>;

/// ⭐ A WORLD THIS CARD CAN CARRY — the world type ([`World`], named once by the build's `tp/N`)
/// together with the card's own law on it: every rank's landing slots take sids of their own, so a
/// world no wider than [`MAX_WORLD`]. Every count the protocol derives from the world is an
/// associated const here, so nothing stores a world size or reads one back.
///
/// Implemented for every [`World`]; a world past the card's sids fails the build at the first use
/// of [`Tp::CHECKED`]:
///
/// ```compile_fail
/// use ktir_superdsc::collective::{Tp, TpWorld};
/// let () = <TpWorld<0> as Tp>::CHECKED;
/// ```
///
/// ```compile_fail
/// use ktir_superdsc::collective::{MAX_WORLD, Tp, TpWorld};
/// let () = <TpWorld<{ MAX_WORLD as usize + 1 }> as Tp>::CHECKED;
/// ```
///
/// ```
/// use ktir_superdsc::collective::{Tp, TpWorld};
/// assert_eq!(<TpWorld<8> as Tp>::MESSAGES_PER_CUT, 2);
/// ```
pub trait Tp: World {
    /// The world's laws on this card, proven at build: at least one rank, and no wider than the
    /// card's sids.
    const CHECKED: () = {
        let () = Self::NONEMPTY;
        assert!(
            Self::RANKS <= MAX_WORLD,
            "every rank's landing slots take a sid of their own: a world wider than the card's sids"
        );
    };
    /// ⭐ HOW MANY MESSAGES ONE RANK'S SEND INTO ONE CUT MAY BE — the card's sids split evenly over
    /// every (sending rank, cut): each message lands through a sid of its own ([`Sid::of`]).
    const MESSAGES_PER_CUT: u32 = {
        let () = Self::CHECKED;
        MAX_SIDS / (Self::RANKS * WINDOW_CUTS as u32)
    };
    /// How many landing slots one rank's sends take: every cut's messages.
    const SLOTS_PER_RANK: u32 = WINDOW_CUTS as u32 * Self::MESSAGES_PER_CUT;
}

impl<T: World> Tp for T {}

/// ONE p2p MESSAGE: a whole, non-zero number of flits, no wider than [`RDMA_MESSAGE_CAP_BYTES`]
/// (the send section's 15-bit flit length field). A wider [`Payload`] is cut into these.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WireBytes(u64);

/// WHAT ONE SEND MOVES: a whole, non-zero number of flits, of any width. On the wire it is a
/// sequence of [`Message`]s — one F-send per [`RDMA_MESSAGE_CAP_BYTES`] chunk, each its own
/// complete send ([`Payload::messages`]), per the count law on [`Message`]: the chunks share
/// nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Payload(u64);

impl Payload {
    /// `Some` iff `bytes` is a non-zero flit multiple.
    pub const fn new(bytes: u64) -> Option<Self> {
        if bytes == 0 || !bytes.is_multiple_of(FLIT_BYTES) {
            return None;
        }
        Some(Self(bytes))
    }

    pub const fn get(self) -> u64 {
        self.0
    }

    /// How many messages carry it.
    pub const fn message_count(self) -> u32 {
        self.0.div_ceil(RDMA_MESSAGE_CAP_BYTES) as u32
    }

    /// Its messages, in order: whole caps, then the remainder. They tile the payload exactly.
    pub fn messages(self) -> impl Iterator<Item = Message> {
        let n = self.message_count();
        (0..n).map(move |i| {
            let offset = u64::from(i) * RDMA_MESSAGE_CAP_BYTES;
            let Some(bytes) = WireBytes::new((self.0 - offset).min(RDMA_MESSAGE_CAP_BYTES)) else {
                unreachable!("a flit-multiple remainder within the cap is one message")
            };
            Message { offset, bytes }
        })
    }
}

impl From<WireBytes> for Payload {
    fn from(w: WireBytes) -> Self {
        Self(w.0)
    }
}

/// One message of a [`Payload`]: where it starts inside the payload and how much it carries. It is
/// a complete send in itself, carrying none of a run's protocol bits — a message never knows its
/// siblings.
///
/// THE COUNT LAW (measured on four cards, #1429), stated here once — every other mention links
/// to this one: the wdone counter bumps ONCE PER RUN, ON THE LAST MESSAGE, on the sid that
/// message carries, and a wait consumes exactly one count. A run spanning messages therefore
/// leaves every non-last message's landing slot uncounted and its wait unsatisfiable — the
/// 1024-row prefill wedge — so every message is emitted as its own run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Message {
    pub offset: u64,
    pub bytes: WireBytes,
}

impl WireBytes {
    /// `Some` iff `bytes` is a non-zero flit multiple within the message cap.
    pub const fn new(bytes: u64) -> Option<Self> {
        if bytes == 0 || !bytes.is_multiple_of(FLIT_BYTES) || bytes > RDMA_MESSAGE_CAP_BYTES {
            return None;
        }
        Some(Self(bytes))
    }

    /// The widest payload one message can carry.
    pub const CAP: Self = Self(RDMA_MESSAGE_CAP_BYTES);

    pub const fn get(self) -> u64 {
        self.0
    }
}

/// The most token rows any bundle of a forward hands a collective. The pool's prompt window
/// (`PagedKvPool::PREFILL_CHUNK_SLOTS`) bounds every prefill chunk, and every decode batch is
/// narrower (asserted below).
pub const WINDOW_ROWS: u32 = crate::sdsc_abstract::PagedKvPool::PREFILL_CHUNK_SLOTS as u32;

const _: () = assert!(
    crate::sdsc_abstract::PagedKvPool::WIDEST_BATCH_RUNG <= WINDOW_ROWS,
    "a decode batch wider than the prompt window would hand a collective more rows than the \
     receive window holds"
);

/// The most answer rows any bundle of a forward hands a collective: one per request the step
/// seats, and admission is bounded by the widest batch rung (`PagedKvPool::WIDEST_BATCH_RUNG`).
pub const ANSWER_ROWS: u32 = crate::sdsc_abstract::PagedKvPool::WIDEST_BATCH_RUNG;

/// ⭐ WHAT A COLLECTIVE'S OPERAND ROWS ARE, and so the most of them any bundle of a forward hands
/// it — a bound of the kind, never a bundle's own row count, so every bundle of a forward sizes
/// the same receive window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectiveRows {
    /// One row per token of the step: at most [`WINDOW_ROWS`].
    Tokens,
    /// One row per request the step answers (the result projection's chain, which a prefill
    /// chunk computes at its sampled rows only): at most [`ANSWER_ROWS`].
    Answers,
}

impl CollectiveRows {
    /// The most rows of this kind any bundle hands a collective.
    pub const fn bound(self) -> u32 {
        match self {
            Self::Tokens => WINDOW_ROWS,
            Self::Answers => ANSWER_ROWS,
        }
    }
}

/// ⭐ ONE COLLECTIVE'S OPERAND, AS THE WINDOW SEES IT: its kind of rows and its columns. Its block
/// ([`Self::block_bytes`]) is the most bytes any bundle of the forward hands that collective.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollectiveOperand {
    rows: CollectiveRows,
    cols: u32,
}

impl CollectiveOperand {
    pub const fn new(rows: CollectiveRows, cols: u32) -> Self {
        Self { rows, cols }
    }

    pub const fn rows(self) -> CollectiveRows {
        self.rows
    }

    pub const fn cols(self) -> u32 {
        self.cols
    }

    /// [`CollectiveRows::bound`] rows of the operand's columns, stick-rounded fp16.
    pub const fn block_bytes(self) -> u64 {
        self.cols.next_multiple_of(STICK_ELEMS) as u64
            * <Fp16 as DataFormat>::WORD_LENGTH as u64
            * self.rows.bound() as u64
    }
}

/// How many disjoint cuts the receive window is ([`crate::reserved_tids::TP_WINDOW_CUTS`]).
pub const WINDOW_CUTS: usize = crate::reserved_tids::TP_WINDOW_CUTS as usize;

/// ⭐ WHICH CUT OF THE RECEIVE WINDOW A COLLECTIVE USES — its send lands there, its consume reads
/// there. A baked fact of the consume ([`TpConsume::cut`]), never re-derived at load, and minted
/// for a whole forward at once ([`ForwardCuts::of`]).
///
/// ⭐ THE LAW: NO TWO COLLECTIVES A CARD PLAYS BACK TO BACK SHARE A CUT. By the pipeline's own
/// order: a send carries the CTRL barrier, so this rank's send for the collective after `k` cannot
/// start until its consume of `k` has completed; the peer cannot finish that next collective until
/// the send lands; and only past it can the peer send for the one after — the first that may land
/// in `k`'s cut again. So no send lands in a cut its receiver is still reading, with no reverse
/// signal (#1009 review, item 4: disjoint cuts of the one window). Each cut's messages land through
/// sids of their own ([`LandingSlot`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WindowCut(u32);

impl WindowCut {
    /// Every cut of the window, in the window's own order.
    pub const ALL: [Self; WINDOW_CUTS] = {
        let mut all = [Self(0); WINDOW_CUTS];
        let mut k = 0;
        while k < WINDOW_CUTS {
            all[k] = Self(k as u32);
            k += 1;
        }
        all
    };

    /// The seats of [`ForwardCuts`]' law, each a cut the window has ([`Self::baked`]'s own proof).
    /// A unit's first collective, of two or more.
    const FIRST: Self = Self::baked(0);
    /// A unit's last collective, of two or more.
    const LAST: Self = Self::baked(1);
    /// The other cut the collectives between a unit's first and last alternate over, with
    /// [`Self::FIRST`].
    const BETWEEN: Self = Self::baked(2);
    /// A prefix's only collective.
    const ONLY_OF_PREFIX: Self = Self::baked(2);
    /// A suffix's only collective.
    const ONLY_OF_SUFFIX: Self = Self::baked(3);

    /// Re-mint from the index the `#[forward]` macro bakes.
    ///
    /// ```compile_fail
    /// use ktir_superdsc::collective::WindowCut;
    /// const C: WindowCut = WindowCut::baked(4);
    /// ```
    pub const fn baked(cut: u32) -> Self {
        assert!(
            (cut as usize) < WINDOW_CUTS,
            "a consume names a window cut the window does not have"
        );
        Self(cut)
    }

    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// The tid sender `from`'s block of this cut carries — what a consume program binds to read
    /// `from`'s fragment, and what the layout places at [`RecvWindow::block_offset`].
    pub const fn block_tid<T: Tp>(self, from: Rank<T>) -> u32 {
        crate::reserved_tids::tp_recv_block_tid(self.0, from.get())
    }
}

/// A launch unit of a forward: what one launch plays whole, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchUnit {
    /// What runs once ahead of the layers.
    Prefix,
    /// One layer body, which a forward replays for every layer of its class.
    Layer,
    /// What runs once past the layers.
    Suffix,
}

/// Why a forward's collectives have no cuts ([`ForwardCuts::of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutRefusal {
    /// Layer body `layer` holds exactly one collective: a forward replays the body for the next
    /// layer of its class, and the one cut it bakes would follow itself.
    OnlyInLayer { layer: usize },
    /// `unit` holds exactly one collective and layer body `layer` holds none: a forward of such
    /// layers alone would play that one collective back to back with itself.
    OnlyBesideLayerOfNone { unit: LaunchUnit, layer: usize },
}

impl std::fmt::Display for CutRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OnlyInLayer { layer } => write!(
                f,
                "layer body {layer} holds exactly one collective — the forward replays the body \
                 for every layer of its class, so that collective's receive-window cut would \
                 follow itself"
            ),
            Self::OnlyBesideLayerOfNone { unit, layer } => write!(
                f,
                "the {unit:?} holds exactly one collective and layer body {layer} holds none — a \
                 forward over such layers plays that one collective back to back with itself, in \
                 one receive-window cut"
            ),
        }
    }
}

/// ⭐ THE CUT OF EVERY COLLECTIVE OF A FORWARD — [`WindowCut`]'s law, minted once for the whole
/// forward from how many collectives each of its launch units holds. A card plays a forward as
/// its prefix, one layer body per layer (the SAME body for every layer of a class, so a cut is a
/// fact of the body, never of the layer), and its suffix; a prompt chunk that does not finish its
/// prompt stops before the suffix, and the next forward starts behind either end. So a cut is a
/// collective's SEAT IN ITS UNIT, chosen so that any unit may follow any other:
///
/// - a unit of two or more: its first takes cut 0, its last cut 1, and the ones between
///   alternate cut 2 and cut 0 — no two neighbours inside it share a cut, and every unit of two or
///   more starts on a cut no unit of two or more ends on;
/// - a prefix's only collective takes cut 2: what plays ahead of it ends on cut 1 or cut 3, and
///   the layer behind it starts on cut 0;
/// - a suffix's only collective takes cut 3: the layer ahead of it ends on cut 1, and the next
///   forward starts on cut 0 or cut 2;
/// - a layer body's only collective has no cut ([`CutRefusal::OnlyInLayer`]), and neither has a
///   prefix's or suffix's only collective beside a layer body of none
///   ([`CutRefusal::OnlyBesideLayerOfNone`]).
///
/// An un-rolled graph is one unit, played once from its first node to its last
/// ([`Self::unrolled`]): nothing replays it, so its collectives take a unit's seats and it has no
/// refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForwardCuts {
    prefix: Vec<WindowCut>,
    layers: Vec<Vec<WindowCut>>,
    suffix: Vec<WindowCut>,
}

impl ForwardCuts {
    /// The cuts of a forward whose prefix holds `prefix` collectives, whose layer bodies hold
    /// `layers` (one count per body) and whose suffix holds `suffix`.
    pub fn of(prefix: usize, layers: &[usize], suffix: usize) -> Result<Self, CutRefusal> {
        if let Some(layer) = layers.iter().position(|&n| n == 1) {
            return Err(CutRefusal::OnlyInLayer { layer });
        }
        if let Some(layer) = layers.iter().position(|&n| n == 0) {
            for (unit, n) in [(LaunchUnit::Prefix, prefix), (LaunchUnit::Suffix, suffix)] {
                if n == 1 {
                    return Err(CutRefusal::OnlyBesideLayerOfNone { unit, layer });
                }
            }
        }
        Ok(Self {
            prefix: Self::seats(prefix, WindowCut::ONLY_OF_PREFIX),
            // No layer body holds exactly one (refused above), so its `only` is never read.
            layers: layers
                .iter()
                .map(|&n| Self::seats(n, WindowCut::FIRST))
                .collect(),
            suffix: Self::seats(suffix, WindowCut::ONLY_OF_SUFFIX),
        })
    }

    /// The cuts of an un-rolled graph of `collectives`: one unit, with no layer body and no
    /// suffix.
    pub fn unrolled(collectives: usize) -> Self {
        Self {
            prefix: Self::seats(collectives, WindowCut::ONLY_OF_PREFIX),
            layers: Vec::new(),
            suffix: Vec::new(),
        }
    }

    /// A unit's cuts by seat, for a unit of `n` collectives. `only` is the cut of a unit's only
    /// collective.
    fn seats(n: usize, only: WindowCut) -> Vec<WindowCut> {
        (0..n)
            .map(|i| match (i, n) {
                (_, 1) => only,
                (0, _) => WindowCut::FIRST,
                (i, n) if i + 1 == n => WindowCut::LAST,
                (i, _) if i % 2 == 1 => WindowCut::BETWEEN,
                _ => WindowCut::FIRST,
            })
            .collect()
    }

    /// Each unit's cuts in the order the forward was stated: the prefix's, every layer body's,
    /// the suffix's — one cut per collective, in the unit's own play order.
    pub fn units(&self) -> impl Iterator<Item = &[WindowCut]> {
        std::iter::once(self.prefix.as_slice())
            .chain(self.layers.iter().map(Vec::as_slice))
            .chain(std::iter::once(self.suffix.as_slice()))
    }
}

/// ⭐ HOW A LAUNCH WHOSE PICK NOBODY READS ENDS. A prompt chunk that does not finish its prompt
/// stops before its suffix: the card runs the next forward behind it with no collect between
/// them, and [`ForwardCuts`]' seats hold across that boundary as across every other. A decode
/// step always runs its suffix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoppedEnd {
    /// The launch stops before its suffix, and nothing past its bodies runs.
    SkipsSuffix,
    /// The launch runs its suffix, and its pick is never read.
    RunsSuffix,
}

/// ⭐ ONE MESSAGE'S FIXED PLACE IN A SENDER'S BLOCK OF THE RECEIVE WINDOW: message `message` of a
/// send into cut `cut`, at the sender's block of that cut plus `message` whole messages
/// ([`RecvWindow::slot_offset`]). The slot is the SENDER'S budget: which rank sent it is the sid
/// ([`Sid::of`]).
///
/// WHY A SLOT IS A SID. An F-send lands where the receiver's `XSEG[sid]` entry points, and the
/// engine adds nothing — the send's own xseg word decides no landing (measured on card, #1009: E8a;
/// "one sid plus one static table entry is one landing address"). So two messages that must land
/// apart must signal on two sids. Each slot's entry is programmed ONCE, at link, to the slot's
/// address; every send and every wait names its slot's sid; nothing re-points a table entry at run
/// time (the T-send's re-pointing fires an unpaired write-done count, #1009).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LandingSlot<T: Tp> {
    cut: WindowCut,
    message: u32,
    world: core::marker::PhantomData<T>,
}

impl<T: Tp> LandingSlot<T> {
    /// Message `message` of a send into `cut`; `None` past [`Tp::MESSAGES_PER_CUT`].
    pub const fn of(cut: WindowCut, message: u32) -> Option<Self> {
        if message < T::MESSAGES_PER_CUT {
            Some(Self {
                cut,
                message,
                world: core::marker::PhantomData,
            })
        } else {
            None
        }
    }

    pub const fn cut(self) -> WindowCut {
        self.cut
    }

    pub const fn message(self) -> u32 {
        self.message
    }

    /// The slot's place in a rank's budget, `< T::SLOTS_PER_RANK`.
    pub const fn index(self) -> u32 {
        self.cut.0 * T::MESSAGES_PER_CUT + self.message
    }
}

/// WHAT ONE COLLECTIVE'S SEND MOVES: a [`Payload`] of at most [`Tp::MESSAGES_PER_CUT`] messages
/// — one block's worth of slots, so every message it is cut into has a slot to land in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CutPayload<T: Tp>(Payload, core::marker::PhantomData<T>);

impl<T: Tp> CutPayload<T> {
    /// `Some` iff `bytes` is at most the world's messages per cut.
    pub const fn new(bytes: Payload) -> Option<Self> {
        if bytes.message_count() <= T::MESSAGES_PER_CUT {
            Some(Self(bytes, core::marker::PhantomData))
        } else {
            None
        }
    }

    pub const fn get(self) -> Payload {
        self.0
    }

    /// Its messages ([`Payload::messages`]), each with the slot of `cut` it lands in: message `m`
    /// in slot `(cut, m)`.
    pub fn landings(self, cut: WindowCut) -> impl Iterator<Item = (LandingSlot<T>, Message)> {
        // `new` bounds the count by the world's messages per cut, so every index is a slot.
        (0..).zip(self.0.messages()).map(move |(message, m)| {
            (
                LandingSlot {
                    cut,
                    message,
                    world: core::marker::PhantomData,
                },
                m,
            )
        })
    }
}

/// THE RECEIVE WINDOW — one per card, where every peer's sends land. One typed triple, the same in
/// every bundle of a forward (prefill, decode, every rung), so a send baked into one bundle and the
/// consume baked into another always name the same bytes.
///
/// It lives in the weight segment ([`WINDOW_SEGMENT`]), the one process-shared,
/// placement-stable segment, above the packed weights: [`WINDOW_CUTS`] equal, adjacent cuts, each
/// ONE BLOCK PER RANK of the world, each block [`RecvWindow::block_for`] the forward's collective
/// operands — never one bundle's own need. Rank `s`'s fragment lands in block `s` on
/// every card (a card's own block goes unused: its share is read from its own operand), through
/// the block's run of fixed landing slots ([`RecvWindow::slots_from`]), one `XSEG` entry per slot
/// per peer, each pointing at its slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RecvWindow<T: Tp> {
    offset: u64,
    block: Payload,
    world: core::marker::PhantomData<T>,
}

/// The segment every world's receive window lives in: the weight segment (seg1).
pub const WINDOW_SEGMENT: u32 = 1;

impl<T: Tp> RecvWindow<T> {
    /// The window at `offset`, of [`WINDOW_CUTS`] cuts of one `block`-byte block per rank. `Some`
    /// iff `offset` is flit-aligned and a block is at most the world's messages per cut — a slot
    /// each.
    pub const fn new(offset: u64, block: Payload) -> Option<Self> {
        if !offset.is_multiple_of(FLIT_BYTES) || block.message_count() > T::MESSAGES_PER_CUT {
            return None;
        }
        Some(Self {
            offset,
            block,
            world: core::marker::PhantomData,
        })
    }

    pub const fn offset(self) -> u64 {
        self.offset
    }

    /// One sender's block: what one fragment may be.
    pub const fn block(self) -> Payload {
        self.block
    }

    /// One cut's bytes — a block per rank.
    pub const fn cut_bytes(self) -> u64 {
        T::RANKS as u64 * self.block.0
    }

    /// Where `cut` starts in the segment.
    pub const fn cut_offset(self, cut: WindowCut) -> u64 {
        self.offset + cut.0 as u64 * self.cut_bytes()
    }

    /// Where `from`'s block of `cut` starts in the segment — where rank `from`'s send into `cut`
    /// lands, on every card.
    pub const fn block_offset(self, cut: WindowCut, from: Rank<T>) -> u64 {
        self.cut_offset(cut) + from.get() as u64 * self.block.0
    }

    /// Where `slot` of `from`'s block starts in the segment: the block, plus the whole messages
    /// before it.
    pub const fn slot_offset(self, from: Rank<T>, slot: LandingSlot<T>) -> u64 {
        self.block_offset(slot.cut, from) + slot.message as u64 * RDMA_MESSAGE_CAP_BYTES
    }

    /// ⭐ EVERY SLOT `from`'S SENDS CAN LAND IN, with its offset in the segment — each cut's run
    /// of messages in `from`'s block. What a receiver programs for that sender, one `XSEG` entry
    /// per slot, at link.
    pub fn slots_from(self, from: Rank<T>) -> impl Iterator<Item = (LandingSlot<T>, u64)> {
        WindowCut::ALL.into_iter().flat_map(move |cut| {
            (0..self.block.message_count()).filter_map(move |m| {
                LandingSlot::of(cut, m).map(|slot| (slot, self.slot_offset(from, slot)))
            })
        })
    }

    /// The whole window's bytes — every cut.
    pub const fn size(self) -> u64 {
        WINDOW_CUTS as u64 * self.cut_bytes()
    }

    /// One past the window's last byte — the weight segment must reserve up to here.
    pub const fn end(self) -> u64 {
        self.offset + self.size()
    }

    /// ⭐ ONE BLOCK A FORWARD'S COLLECTIVES NEED: the block of its widest collective operand
    /// ([`CollectiveOperand::block_bytes`]). It reads only each operand's kind of rows and its
    /// COLUMNS (the forward's) — never a bundle's own row count — so every bundle of one forward
    /// places the same window, as the link's `XSEG` entries and the shared weight segment require.
    /// Any fragment of any collective of the forward fits a block whole, so a collective is ONE
    /// fragment and its send is a run of messages ([`Payload::messages`]), each landing in a slot
    /// of its own. `None` for no columns, or for a block wider than the world's messages per cut —
    /// more slots than a rank's sid budget holds.
    pub const fn block_bytes_for(widest: CollectiveOperand) -> Option<Payload> {
        match Payload::new(widest.block_bytes()) {
            Some(block) if block.message_count() <= T::MESSAGES_PER_CUT => Some(block),
            _ => None,
        }
    }

    /// The block [`Self::block_bytes_for`] the widest of `operands`: `Ok(None)` for none (a
    /// forward with no collective), `Err` naming the widest when no window of this world holds it.
    pub fn block_for(
        operands: impl IntoIterator<Item = CollectiveOperand>,
    ) -> Result<Option<Payload>, CollectiveOperand> {
        match operands.into_iter().max_by_key(|o| o.block_bytes()) {
            None => Ok(None),
            Some(widest) => Self::block_bytes_for(widest).map(Some).ok_or(widest),
        }
    }
}

/// A write-done sid — and the `XSEG` entry its message lands through. ONE PER (SENDING RANK,
/// LANDING SLOT): the receiver's counter for "this slot of that sender's landed" and the entry
/// pointing at that slot of the sender's block, whatever the collective — so the count of
/// collectives in a forward never meets the card's sid budget, and a world takes at most every sid
/// ([`Tp::MESSAGES_PER_CUT`] divides them).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Sid(u8);

impl Sid {
    /// The sid `sender`'s message into `slot` signals on.
    pub const fn of<T: Tp>(sender: Rank<T>, slot: LandingSlot<T>) -> Self {
        // `rank < RANKS`, `slot.index() < SLOTS_PER_RANK`, and `RANKS · SLOTS_PER_RANK ≤ MAX_SIDS`.
        Self((Self::first_of(sender) + slot.index()) as u8)
    }

    /// ⭐ EVERY SID `sender`'s MESSAGES SIGNAL ON — its first and its last, every one between them
    /// its too: a sender's slots take consecutive sids ([`Self::of`]), its whole budget of
    /// [`Tp::SLOTS_PER_RANK`]. What a cross-root peer route pins of the peer's sid regions.
    pub const fn span_of<T: Tp>(sender: Rank<T>) -> (Self, Self) {
        let first = Self::first_of(sender);
        (
            Self(first as u8),
            Self((first + T::SLOTS_PER_RANK - 1) as u8),
        )
    }

    /// `sender`'s first sid: the senders' budgets tile the sids in rank order.
    const fn first_of<T: Tp>(sender: Rank<T>) -> u32 {
        sender.get() * T::SLOTS_PER_RANK
    }

    pub const fn get(self) -> u8 {
        self.0
    }
}

/// Which collective a consume group runs. Mirrors the shared analysis's kinds; the emitter maps
/// them exhaustively.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CollectiveKind {
    /// The consumes sum every rank's partial, one pairwise round each: a round adds its partner's
    /// running sum to this rank's ([`Exchange::Pairwise`]).
    AllReduce,
    /// The consume places every rank's block at that rank's columns.
    AllGather,
    /// The consumes sum every rank's partial in the pairwise tree and each rank keeps its own
    /// column block of the sum ([`Exchange::Scatter`]): the first half of an all-reduce whose
    /// operand's width splits, the all-gather after it the second.
    ReduceScatter,
}

impl CollectiveKind {
    /// ⭐ HOW MANY EXCHANGES ONE COLLECTIVE OF THIS KIND MAKES IN WORLD `T` — an all-reduce one per
    /// pairwise round ([`World::PAIRWISE_ROUNDS`], none in a world of one), an all-gather one: its
    /// every-peer exchange, a reduce-scatter one: its scatter.
    ///
    /// ⛔ THE KIND DOES NOT CONSTRUCT ITS EXCHANGES: a reduce-scatter's carries its operand's
    /// block (rank 0's, [`Exchange::Scatter`]), a fact the kind does not know — the lowering
    /// mints it where the operand is (`lower_subtile_tape_to_ktir::reduce_scatter_consumes`),
    /// and enumerates the kinds that do state theirs there: an all-reduce's pairwise rounds, an
    /// all-gather's one every-peer.
    pub const fn exchange_count<T: Tp>(self) -> u32 {
        match self {
            Self::AllReduce => T::PAIRWISE_ROUNDS,
            Self::AllGather | Self::ReduceScatter => 1,
        }
    }

    /// ⭐⭐ THE CONSUME GROUPS ONE COLLECTIVE OF THIS KIND LOWERS TO IN WORLD `T` — one per (rank,
    /// exchange), each its own launch group (a consume's programs fuse into one group, and no two
    /// consumes share one). The lowering emits by it and the bake's budget
    /// (`superdsc_bake::WorldGroups`) holds every world's collective groups to it. At `W = 8` an
    /// all-reduce is 8 × 3 = 24, an all-gather 8.
    pub const fn consume_groups<T: Tp>(self) -> u32 {
        T::RANKS * self.exchange_count::<T>()
    }
}

/// ⭐ WHO A CONSUME'S SENDS GO TO AND WHOSE LANDINGS ITS WAITS COUNT — the consume's exchange.
/// The CB pipeline (the bundle crate's `collective::group_steps`), the card's control blocks and
/// the bake's emulator gate all read the peers off [`Exchange::peers`], so they cannot disagree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Exchange<T: Tp> {
    /// Every peer, once: this rank's fragment into every peer's window, every peer's awaited (the
    /// all-gather).
    EveryPeer,
    /// ⭐ ONE ROUND OF spyre-comms' `AllReduce_PairwisePow2` — this rank's running sum to its
    /// partner at `round` ([`Rank::partner`]), and that partner's awaited. The partner differs
    /// every round of one all-reduce, so each round's message lands in its own sender's block of
    /// the collective's cut.
    Pairwise(PairwiseRound<T>),
    /// ⭐ A SCATTER — every peer, once: the send to peer `p` moves `p`'s column block `block` of
    /// this rank's operand ([`TpConsume::send_fragment`]), and every peer's awaited. The landing is
    /// every exchange's own law, unchanged by which block a send moves: the sender's own block of
    /// the collective's cut, from its start (the reduce-scatter's one exchange).
    Scatter {
        /// Rank 0's block of the operand's `W` even column blocks — the block the even-split law
        /// mints ([`Fragment::baked`]): `sticks` = one block's, `first_stick` 0, the operand's
        /// rows. Peer `p`'s send moves the same shape at `p · sticks`.
        block: Fragment,
    },
}

impl<T: Tp> Exchange<T> {
    /// ⭐ THE KIND OF THE COLLECTIVE THIS EXCHANGE BELONGS TO — every reader of a consume's kind
    /// ([`TpConsume`]) reads it off the exchange, so the two cannot disagree. A pairwise exchange
    /// is a round of an all-reduce, the every-peer exchange is an all-gather, the scatter a
    /// reduce-scatter.
    pub const fn kind(self) -> CollectiveKind {
        match self {
            Self::EveryPeer => CollectiveKind::AllGather,
            Self::Pairwise(_) => CollectiveKind::AllReduce,
            Self::Scatter { .. } => CollectiveKind::ReduceScatter,
        }
    }

    /// This exchange's place in its collective's order: a pairwise exchange its round, the
    /// every-peer exchange and the scatter the one and only.
    pub const fn index(self) -> u32 {
        match self {
            Self::EveryPeer | Self::Scatter { .. } => 0,
            Self::Pairwise(round) => round.get(),
        }
    }

    /// The peers rank `me` sends to and waits on in this exchange, in rank order.
    pub fn peers(self, me: Rank<T>) -> impl Iterator<Item = Rank<T>> {
        let pairwise = match self {
            Self::EveryPeer | Self::Scatter { .. } => None,
            Self::Pairwise(round) => Some(me.partner(round)),
        };
        me.peers()
            .filter(move |p| pairwise.is_none_or(|partner| *p == partner))
    }
}

/// One fragment of a collective's operand: a run of whole stick columns, which is one contiguous
/// transfer. Minted only by [`fragments`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fragment {
    first_stick: u32,
    sticks: u32,
    rows: u32,
    bytes: Payload,
}

impl Fragment {
    /// Re-mint a fragment from the parts the `#[forward]` macro bakes as tokens. A `const fn` and
    /// the bundle is a `static`, so parts that carry no payload — parts no cut could have produced —
    /// fail the BUILD of the crate that bakes them:
    ///
    /// ```compile_fail
    /// use ktir_superdsc::collective::Fragment;
    /// // A fragment of no rows moves nothing.
    /// const F: Fragment = Fragment::baked(0, 1, 0);
    /// ```
    ///
    /// A fragment wider than one message is a payload like any other — its send is several:
    ///
    /// ```
    /// use ktir_superdsc::collective::Fragment;
    /// // One stick column of 40 000 rows is 5 MB: two messages.
    /// const F: Fragment = Fragment::baked(0, 1, 40_000);
    /// assert_eq!(F.bytes().message_count(), 2);
    /// ```
    pub const fn baked(first_stick: u32, sticks: u32, rows: u32) -> Self {
        match Payload::new(sticks as u64 * rows as u64 * STICK_BYTES) {
            Some(bytes) => Self {
                first_stick,
                sticks,
                rows,
                bytes,
            },
            None => panic!("a baked fragment that carries no whole-flit payload"),
        }
    }

    /// The first stick column it carries.
    pub const fn first_stick(self) -> u32 {
        self.first_stick
    }

    /// How many stick columns it carries.
    pub const fn sticks(self) -> u32 {
        self.sticks
    }

    /// The fragment's first column (an element index, stick-aligned).
    pub const fn first_col(self) -> u32 {
        self.first_stick * STICK_ELEMS
    }

    /// How many columns it carries (whole sticks).
    pub const fn cols(self) -> u32 {
        self.sticks * STICK_ELEMS
    }

    /// The rows every stick column holds.
    pub const fn rows(self) -> u32 {
        self.rows
    }

    /// Where it starts inside the operand's placement.
    pub const fn byte_offset(self) -> u64 {
        self.first_stick as u64 * self.rows as u64 * STICK_BYTES
    }

    /// What one send carries.
    pub const fn bytes(self) -> Payload {
        self.bytes
    }
}

/// Why an operand cannot be cut into fragments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FragmentRefusal {
    /// The operand's columns are not whole sticks — not a layout a stick-column run can cover. The
    /// shared analysis splits only at whole sticks, so this refuses a shape it never mints.
    RaggedCols { cols: u32 },
    /// One stick column alone is wider than the cut's width.
    StickColumnPastWidth { rows: u32 },
    /// The operand's block ([`CollectiveOperand::block_bytes`]) is more messages than one rank's
    /// send into a cut may be ([`Tp::MESSAGES_PER_CUT`]): no window of the world holds it.
    BlockPastWindow { operand: CollectiveOperand },
}

/// A `[rows, cols]` fp16 operand cut into fragments of whole stick columns, each at most `width`
/// bytes, tiling it exactly in column order.
pub fn fragments(rows: u32, cols: u32, width: Payload) -> Result<Vec<Fragment>, FragmentRefusal> {
    if cols == 0 || !cols.is_multiple_of(STICK_ELEMS) {
        return Err(FragmentRefusal::RaggedCols { cols });
    }
    let column_bytes = u64::from(rows) * STICK_BYTES;
    let per = width.get().checked_div(column_bytes).unwrap_or(0);
    if per == 0 {
        return Err(FragmentRefusal::StickColumnPastWidth { rows });
    }
    let total = cols / STICK_ELEMS;
    let mut out = Vec::new();
    let mut first_stick = 0;
    while first_stick < total {
        let sticks = per.min(u64::from(total - first_stick)) as u32;
        // Whole stick columns, each a flit multiple, within `width` — always a payload.
        let Some(bytes) = Payload::new(u64::from(sticks) * column_bytes) else {
            unreachable!("whole stick columns within the width are a payload")
        };
        out.push(Fragment {
            first_stick,
            sticks,
            rows,
            bytes,
        });
        first_stick += sticks;
    }
    Ok(out)
}

/// ⭐ WHAT MAKES A LAUNCH GROUP A COLLECTIVE'S CONSUME — carried on the group, so a bundle's CB
/// pipeline is a function of its own groups (the bundle crate's `collective::cb_pipeline`) and a
/// rolled body replays its collectives per layer exactly as it replays its launches.
///
/// ⭐ AND IT NAMES THE SEND. The send in front of a consume is not a program but an F-send control
/// block (device p2p RDMA, flex-rs `scheduler::build_rdma_send_cb`): this rank's `fragment`
/// of `operand`, from its own placement, into the peer's receive window. Everything it moves is
/// named here, so a consume and its send cannot come apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TpConsume<T: Tp> {
    /// The tensor this rank SENDS — the collective's operand, read from its own placement.
    pub operand: crate::place::PlaceId,
    /// Which run of the operand's stick columns this rank sends, and this consume covers.
    pub fragment: Fragment,
    /// The one rank that launches this consume. A consume reads its own share from its own operand
    /// and every peer's from the window, so which operand is whose depends on the rank: the bake
    /// carries one consume per rank, and each session plays its own.
    pub plays_at: Rank<T>,
    /// The window cut the sends land in and the consume reads.
    pub cut: WindowCut,
    /// Who the sends go to and whose landings the waits count.
    pub exchange: Exchange<T>,
}

impl<T: Tp> TpConsume<T> {
    /// ⭐ WHAT THIS RANK SENDS TO `peer` — the fragment the send to `peer` moves, read from the
    /// same operand placement. Every exchange but a scatter sends the one fragment the consume
    /// carries ([`Self::fragment`]): an all-gather's every peer gets this rank's block, a pairwise
    /// round's partner its running sum. A scatter's every peer gets ITS OWN column block of the
    /// operand — the exchange's `block` (rank 0's, the even-split law's one spelling,
    /// [`Exchange::Scatter`]): peer `p`'s the same shape at stick `p · block.sticks()` —
    /// equal-sized messages, so a run's landing slots and its wait enumerate peer-agnostically.
    /// The LANDING is unchanged by which block a send moves: the sender's own block of the cut,
    /// from its start.
    pub const fn send_fragment(self, peer: Rank<T>) -> Fragment {
        match self.exchange {
            Exchange::Scatter { block } => {
                Fragment::baked(peer.get() * block.sticks(), block.sticks(), block.rows())
            }
            Exchange::EveryPeer | Exchange::Pairwise(_) => self.fragment,
        }
    }

    /// Whether the session running as `session` launches this consume.
    pub fn launches_on(self, session: Rank<T>) -> bool {
        self.plays_at == session
    }

    /// ⭐ WHETHER THIS CONSUME OPENS ITS COLLECTIVE — rank 0's first exchange, which every
    /// collective has exactly one of. Counting these counts the collectives a world's launch
    /// groups carry.
    pub fn opens(self) -> bool {
        self.plays_at.get() == 0 && self.exchange.index() == 0
    }

    /// The peers this consume's rank sends to and waits on.
    pub fn peers(self) -> impl Iterator<Item = Rank<T>> {
        self.exchange.peers(self.plays_at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ⭐ NO TWO COLLECTIVES PLAYED BACK TO BACK SHARE A CUT, whatever a forward's units hold and
    /// however it ends: every forward of up to five collectives a unit over two layer bodies is
    /// played three times running — its prefix, each body behind itself and behind the other, and
    /// its suffix or a stop before it — and every neighbouring pair of cuts differs. The shapes
    /// with no such cuts are exactly the refused ones.
    #[test]
    fn no_two_collectives_played_back_to_back_share_a_cut() {
        let layer_counts = [0usize, 2, 3, 4, 5];
        for p in 0..=5usize {
            for s in 0..=5usize {
                for a in layer_counts {
                    for b in layer_counts {
                        let only_beside_none = (a == 0 || b == 0) && (p == 1 || s == 1);
                        let cuts = match ForwardCuts::of(p, &[a, b], s) {
                            Ok(cuts) => cuts,
                            Err(refusal) => {
                                assert!(only_beside_none, "{p} [{a}, {b}] {s}: {refusal}");
                                continue;
                            }
                        };
                        assert!(!only_beside_none, "{p} [{a}, {b}] {s} was given cuts");
                        let units: Vec<&[WindowCut]> = cuts.units().collect();
                        let (prefix, body_a, body_b, suffix) =
                            (units[0], units[1], units[2], units[3]);
                        assert_eq!(
                            (prefix.len(), body_a.len(), body_b.len(), suffix.len()),
                            (p, a, b, s),
                            "one cut per collective"
                        );
                        let forward = |stops: bool| -> Vec<WindowCut> {
                            let mut played = prefix.to_vec();
                            for body in [body_a, body_a, body_b, body_a, body_b, body_b] {
                                played.extend_from_slice(body);
                            }
                            if !stops {
                                played.extend_from_slice(suffix);
                            }
                            played
                        };
                        for first_stops in [false, true] {
                            for second_stops in [false, true] {
                                let mut played = forward(first_stops);
                                played.extend(forward(second_stops));
                                played.extend(forward(false));
                                assert!(
                                    played.windows(2).all(|w| w[0] != w[1]),
                                    "{p} [{a}, {b}] {s}, stops {first_stops} then \
                                     {second_stops}: {played:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            ForwardCuts::of(0, &[2, 1], 0),
            Err(CutRefusal::OnlyInLayer { layer: 1 }),
            "a body replayed behind itself cannot hold one collective"
        );
    }

    /// A world's ranks are its own, in order, and each rank's peers are every other rank.
    #[test]
    fn a_ranks_peers_are_every_other_rank() {
        fn check<T: Tp>() {
            let ids: Vec<Rank<T>> = ranks::<T>().collect();
            assert_eq!(ids.len() as u32, T::RANKS);
            assert_eq!(ids.last().map(|r| r.get()), Some(T::RANKS - 1));
            for id in &ids {
                let peers: Vec<u32> = id.peers().map(Rank::get).collect();
                let want: Vec<u32> = (0..T::RANKS).filter(|&r| r != id.get()).collect();
                assert_eq!(peers, want);
            }
        }
        check::<TpWorld<1>>();
        check::<TpWorld<2>>();
        check::<TpWorld<3>>();
        check::<TpWorld<4>>();
        check::<TpWorld<8>>();
        check::<WidestWorld>();
    }

    /// ⭐ THE CONSUME LAW, AT EVERY WORLD: an all-reduce is `W · log2(W)` consume groups, a gather
    /// `W`, a reduce-scatter `W` — and every exchange states the kind of its collective
    /// ([`Exchange::kind`]) — with exactly one consume per collective opening it: the one rank 0
    /// plays on the collective's first exchange.
    #[test]
    fn a_collectives_consume_groups_are_its_worlds_law() {
        fn check<T: Tp>(all_reduce: u32, all_gather: u32) {
            assert_eq!(CollectiveKind::AllReduce.consume_groups::<T>(), all_reduce);
            assert_eq!(CollectiveKind::AllGather.consume_groups::<T>(), all_gather);
            assert_eq!(
                CollectiveKind::ReduceScatter.consume_groups::<T>(),
                T::RANKS
            );
            let fragment = fragments(1, 2048, Payload::from(WireBytes::CAP)).unwrap()[0];
            for kind in [
                CollectiveKind::AllReduce,
                CollectiveKind::AllGather,
                CollectiveKind::ReduceScatter,
            ] {
                // The collective's first exchange, as each of its consumes carries it. A world of
                // one runs no all-reduce exchange at all — nothing to open.
                let Some(exchange) = (match kind {
                    CollectiveKind::AllReduce => {
                        pairwise_rounds::<T>().next().map(Exchange::Pairwise)
                    }
                    CollectiveKind::AllGather => Some(Exchange::EveryPeer),
                    CollectiveKind::ReduceScatter => Some(Exchange::Scatter { block: fragment }),
                }) else {
                    assert_eq!(kind.consume_groups::<T>(), 0);
                    continue;
                };
                assert_eq!(exchange.kind(), kind);
                assert_eq!(exchange.index(), 0);
                let opening = ranks::<T>()
                    .filter(|&me| {
                        TpConsume {
                            operand: crate::place::PlaceId::Act(0),
                            fragment,
                            plays_at: me,
                            cut: WindowCut::ALL[0],
                            exchange,
                        }
                        .opens()
                    })
                    .count();
                let want = usize::from(kind.consume_groups::<T>() > 0);
                assert_eq!(opening, want, "{kind:?} at {}", T::RANKS);
            }
        }
        check::<TpWorld<1>>(0, 1);
        check::<TpWorld<2>>(2, 2);
        check::<TpWorld<4>>(8, 4);
        check::<TpWorld<8>>(24, 8);
    }

    /// ⭐ A SCATTER'S SENDS ARE THE PEERS' OWN BLOCKS: over a `[512, 4096]` operand at `W = 4`,
    /// every peer's fragment is the operand's `[512, 1024]` block at that peer's columns — one
    /// equal message each, `peer · 1 MiB` into the operand's placement — while every other
    /// exchange sends the one fragment the consume carries. The exchange's `block` is rank 0's,
    /// minted by the even-split law.
    #[test]
    fn a_scatters_sends_are_the_peers_own_blocks() {
        type W = TpWorld<4>;
        let operand = fragments(512, 4096, Payload::from(WireBytes::CAP)).unwrap();
        assert_eq!(operand.len(), 1);
        // Rank 0's block: 4096 cols / W = 4 → 1024 cols = 16 sticks, the operand's rows.
        let block = Fragment::baked(0, 16, 512);
        let consume = TpConsume {
            operand: crate::place::PlaceId::Act(0),
            fragment: operand[0],
            plays_at: Rank::<W>::of::<0>(),
            cut: WindowCut::ALL[0],
            exchange: Exchange::Scatter { block },
        };
        assert_eq!(consume.exchange.kind(), CollectiveKind::ReduceScatter);
        for p in ranks::<W>() {
            let f = consume.send_fragment(p);
            assert_eq!(
                (f.first_col(), f.cols(), f.rows()),
                (p.get() * 1024, 1024, 512)
            );
            assert_eq!(f.byte_offset(), u64::from(p.get()) * (1 << 20));
            assert_eq!(f.bytes().message_count(), 1, "one message each");
        }
        // Every other exchange sends the one fragment the consume carries.
        for exchange in [
            Exchange::EveryPeer,
            Exchange::Pairwise(PairwiseRound::baked(0)),
        ] {
            let other = TpConsume {
                exchange,
                ..consume
            };
            for p in ranks::<W>() {
                assert_eq!(other.send_fragment(p), other.fragment);
            }
        }
    }

    /// Every (rank, slot) of a world signals on a sid of its own, all within the card's — at every
    /// world width.
    #[test]
    fn every_rank_and_slot_has_its_own_sid() {
        fn check<T: Tp>() {
            assert!(T::MESSAGES_PER_CUT >= 1);
            let slots: Vec<LandingSlot<T>> = (0..WINDOW_CUTS)
                .flat_map(|k| {
                    (0..T::MESSAGES_PER_CUT)
                        .map(move |m| LandingSlot::of(WindowCut::ALL[k], m).unwrap())
                })
                .collect();
            assert_eq!(slots.len() as u32, T::SLOTS_PER_RANK);
            let sids: std::collections::BTreeSet<u8> = ranks::<T>()
                .flat_map(|r| slots.iter().map(move |&s| Sid::of(r, s).get()))
                .collect();
            assert_eq!(sids.len() as u32, T::RANKS * T::SLOTS_PER_RANK);
            assert!(sids.iter().all(|&s| u32::from(s) < MAX_SIDS));
            assert_eq!(
                LandingSlot::<T>::of(WindowCut::ALL[0], T::MESSAGES_PER_CUT),
                None
            );
        }
        check::<TpWorld<1>>();
        check::<TpWorld<2>>();
        check::<TpWorld<3>>();
        check::<TpWorld<4>>();
        check::<TpWorld<8>>();
        check::<WidestWorld>();
    }

    /// A window's blocks sit at their sender's rank in every cut, its slots tile each block message
    /// by message, and a block wider than the world's slot budget is no window at all.
    #[test]
    fn a_windows_blocks_and_slots_tile_its_cuts() {
        let block = Payload::new(2 * RDMA_MESSAGE_CAP_BYTES + FLIT_BYTES).unwrap();
        let win = RecvWindow::<TpWorld<4>>::new(1 << 20, block).unwrap();
        assert_eq!(win.cut_bytes(), 4 * block.get());
        assert_eq!(win.size(), WINDOW_CUTS as u64 * 4 * block.get());
        let slots: Vec<(u32, u32, u64)> = win
            .slots_from(Rank::<TpWorld<4>>::of::<2>())
            .map(|(s, at)| (s.cut().index() as u32, s.message(), at))
            .collect();
        let at = |c: u64, m: u64| {
            (1 << 20) + c * win.cut_bytes() + 2 * block.get() + m * RDMA_MESSAGE_CAP_BYTES
        };
        // The block is three messages, so three slots in every cut, cut by cut.
        let want: Vec<(u32, u32, u64)> = (0..WINDOW_CUTS as u64)
            .flat_map(|c| (0..3u64).map(move |m| (c as u32, m as u32, at(c, m))))
            .collect();
        assert_eq!(slots, want);
        let widest =
            Payload::new(u64::from(<TpWorld<4> as Tp>::MESSAGES_PER_CUT) * RDMA_MESSAGE_CAP_BYTES)
                .unwrap();
        assert!(RecvWindow::<TpWorld<4>>::new(0, widest).is_some());
        let past = Payload::new(widest.get() + FLIT_BYTES).unwrap();
        assert!(RecvWindow::<TpWorld<4>>::new(0, past).is_none());
        let wide = CollectiveOperand::new(CollectiveRows::Tokens, 1 << 20);
        assert!(RecvWindow::<TpWorld<4>>::block_bytes_for(wide).is_none());
        assert_eq!(RecvWindow::<TpWorld<4>>::block_for([wide]), Err(wide));
        assert_eq!(RecvWindow::<TpWorld<4>>::block_for([]), Ok(None));
    }

    #[test]
    fn a_payload_is_whole_flits_within_the_cap() {
        assert!(WireBytes::new(0).is_none());
        assert!(WireBytes::new(FLIT_BYTES - 1).is_none());
        assert!(WireBytes::new(RDMA_MESSAGE_CAP_BYTES + FLIT_BYTES).is_none());
        assert_eq!(WireBytes::new(FLIT_BYTES).unwrap().get(), FLIT_BYTES);
        assert_eq!(WireBytes::CAP.get(), RDMA_MESSAGE_CAP_BYTES);
    }

    /// A payload is cut into messages: whole caps then the remainder, tiling it exactly — each a
    /// complete send, carrying no run bits.
    #[test]
    fn a_payload_goes_out_as_messages_within_the_cap() {
        assert!(Payload::new(0).is_none());
        assert!(Payload::new(FLIT_BYTES + 1).is_none());
        let cap = RDMA_MESSAGE_CAP_BYTES;
        // ~12.6 MiB — a prefill gather's fragment: three whole caps and a remainder.
        let p = Payload::new(3 * cap + 600 * FLIT_BYTES).unwrap();
        let m: Vec<Message> = p.messages().collect();
        assert_eq!(m.len(), 4);
        assert_eq!(p.message_count(), 4);
        assert_eq!(
            m.iter().map(|x| x.offset).collect::<Vec<_>>(),
            [0, cap, 2 * cap, 3 * cap]
        );
        assert!(m[..3].iter().all(|x| x.bytes == WireBytes::CAP));
        assert_eq!(m[3].bytes.get(), 600 * FLIT_BYTES);
        assert_eq!(m.iter().map(|x| x.bytes.get()).sum::<u64>(), p.get());
        // Exactly one cap is one message.
        let one: Vec<Message> = Payload::from(WireBytes::CAP).messages().collect();
        assert_eq!(
            one,
            [Message {
                offset: 0,
                bytes: WireBytes::CAP
            }]
        );
    }

    /// An operand is cut at whole stick columns, each fragment one contiguous run within the width,
    /// tiling the columns exactly; a ragged width and a too-tall column are refusals.
    #[test]
    fn fragments_are_whole_stick_columns_within_the_width() {
        let cap = Payload::from(WireBytes::CAP);
        // A 512-row prefill chunk of a 4096-wide hidden: 4 MiB, one fragment at the width.
        let one = fragments(512, 4096, cap).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].bytes(), cap);
        // A 1024-row chunk: 8 MiB, two fragments of 32 stick columns each.
        let f = fragments(1024, 4096, cap).unwrap();
        assert_eq!(f.len(), 2);
        assert_eq!((f[0].first_col(), f[0].cols()), (0, 2048));
        assert_eq!((f[1].first_col(), f[1].cols()), (2048, 2048));
        assert_eq!(f[1].byte_offset(), 32 * 1024 * STICK_BYTES);
        assert!(f.iter().all(|x| x.bytes() == cap));
        // The baked re-mint reproduces every cut exactly — what the macro's tokens rebuild.
        for x in f.iter().chain(&one) {
            assert_eq!(Fragment::baked(x.first_stick(), x.sticks(), x.rows()), *x);
        }
        // Decode: one row, one fragment.
        let d = fragments(1, 2048, cap).unwrap();
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].bytes().get(), 2048 * 2);
        assert_eq!(
            fragments(1, 100, cap),
            Err(FragmentRefusal::RaggedCols { cols: 100 })
        );
        assert_eq!(
            fragments(40_000, 64, cap),
            Err(FragmentRefusal::StickColumnPastWidth { rows: 40_000 })
        );
    }
}
