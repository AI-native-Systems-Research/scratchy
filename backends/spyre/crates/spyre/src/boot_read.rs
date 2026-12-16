// SPDX-License-Identifier: Apache-2.0
//! ⭐ THE BOOT READER — the read plan's windows ([`BootPlan`]) read once each, in plan order, from
//! the checkpoint's files into host windows every card's boot stream shares.
//!
//! A window is read into the reader's one arena ([`Arena`]), mapped once when the reader starts,
//! walked by every rank that reads it ([`WeightStream`]), each holding it by a [`Lease`], and its
//! bytes are free again when the last lease drops. The bytes the process holds at once are the
//! arena: the reads in flight and the windows a slower card has yet to walk. The reads go through
//! the page cache: a checkpoint already cached is read from memory, and one that is not is read
//! from the filesystem once, every byte of it, whatever the cache can keep. A source that is not a
//! file view (a buffer the load built) is a window already in hand, and takes no arena bytes.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use crate::allocator::HostBytes;
use crate::boot_plan::{BootPlan, BootTraversal, BootWeight, Piece};
use crate::boot_walk::{DeviceStep, PlayedWalk, SourceElement, Window};
use crate::bundle_code::collective::{PerRank, World};
use crate::host_buf::HostBuf;

/// The source bytes the reader holds at once — its arena: reads in flight and windows not yet
/// walked by every rank — a hand-tuned constant, sized to the boot's peak-RSS target. A plan
/// whose largest file window is larger gets an arena of that window ([`Arena::new`]).
pub const READ_BUDGET_BYTES: usize = 96 << 20;

/// The reads in flight — measured on the card's network filesystem (the checkpoint end to end,
/// read past the page cache): 1 in flight 4.96 s, 4 → 4.11 s, 8 → 3.99 s, 16 → 3.96 s.
pub const READS_IN_FLIGHT: usize = 8;

/// Where one weight's source bytes are: a file range, or bytes in hand.
enum Source {
    File {
        file: Arc<std::fs::File>,
        offset: u64,
        elem: usize,
    },
    Memory {
        bytes: Arc<HostBytes>,
        elem: usize,
    },
}

/// ⭐ THE READ ARENA — every file window's bytes, in one mapping made once when the reader
/// starts and returned when it drops. A window holds the arena bytes its placement gives it
/// ([`Shared::place`]) from its read until its last lease drops; no two windows that hold bytes
/// at once hold the same byte, so its read writes its own bytes and its leases read them with no
/// other window's thread touching them. The arena is only ever reached through
/// [`HostBuf::base`]: no reference to the whole of it is ever made.
struct Arena {
    buf: HostBuf,
}

impl Arena {
    /// `budget` bytes ([`READ_BUDGET_BYTES`] for a boot), or the largest of `windows` when that is
    /// larger — so every window fits the arena alone.
    fn new(budget: usize, windows: impl Iterator<Item = usize>) -> std::io::Result<Self> {
        let len = windows.fold(budget, usize::max);
        HostBuf::zeroed(len)
            .map(|buf| Self { buf })
            .map_err(|e| std::io::Error::other(format!("the read arena: {e}")))
    }
}

/// Where a window's bytes are while it is held: its arena bytes, or its bytes of a source in hand.
enum Place {
    Arena(Range<usize>),
    InHand(Arc<HostBytes>, Range<usize>),
}

/// A window as the reader takes it: its file's bytes `at`, read into its arena bytes, or a
/// window in hand already.
enum Admitted<'s> {
    Read {
        file: &'s std::fs::File,
        at: u64,
        bytes: Range<usize>,
    },
    InHand(Place),
}

/// One window's state in the reader.
enum Slot {
    /// Not ready yet: not taken, or taken and being read.
    Waiting,
    /// Read: its place, and the ranks still to walk it.
    Ready { place: Place, left: u32 },
    /// Every rank that reads it is past it.
    Done,
}

struct State {
    slots: Vec<Slot>,
    next: usize,
    /// The windows that hold arena bytes, in read order, with their bytes — the oldest's start
    /// is where the arena's free bytes end. A window keeps its bytes here until it and every
    /// older one are done, so a window done early never frees bytes an older one still sits
    /// beside.
    live: VecDeque<(usize, Range<usize>)>,
    failed: Option<String>,
}

struct Shared {
    /// Per window, in read order: its weight's source and its source elements.
    windows: Vec<(usize, Range<usize>, u32)>,
    sources: Vec<Source>,
    arena: Arena,
    state: Mutex<State>,
    turn: Condvar,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// ⭐ THE ARENA'S PLACEMENT LAW — `len` bytes at the arena's next free bytes in read order:
    /// just past the newest live window, or from the arena's start when they would cross its
    /// end, and never over the oldest live window's. `None` while they do not fit yet: a live
    /// window has to leave first. The live windows' bytes are one run (or two, wrapped), so the
    /// free bytes past the newest one up to the oldest one are every byte a new window may take.
    fn place(&self, s: &State, len: usize) -> Option<Range<usize>> {
        let cap = self.arena.buf.len();
        let (Some((_, oldest)), Some((_, newest))) = (s.live.front(), s.live.back()) else {
            return Some(0..len);
        };
        let (head, tail) = (oldest.start, newest.end);
        let start = match head < tail {
            // The live bytes run head..tail: the free ones are past tail, then before head.
            true if tail + len <= cap => tail,
            true if len <= head => 0,
            // Wrapped: the free bytes run tail..head.
            false if tail + len <= head => tail,
            true | false => return None,
        };
        Some(start..start + len)
    }

    /// Window `k` as the reader takes it, once the arena has its bytes (`None` until then).
    fn admit<'s>(&'s self, s: &State, k: usize) -> Option<Admitted<'s>> {
        let (w, elems, _) = &self.windows[k];
        match &self.sources[*w] {
            Source::File { file, offset, elem } => {
                self.place(s, elems.len() * elem)
                    .map(|bytes| Admitted::Read {
                        file,
                        at: *offset + (elems.start * elem) as u64,
                        bytes,
                    })
            }
            Source::Memory { bytes, elem } => Some(Admitted::InHand(Place::InHand(
                Arc::clone(bytes),
                elems.start * elem..elems.end * elem,
            ))),
        }
    }

    /// File bytes `at` read into arena bytes `bytes`.
    fn read(&self, file: &std::fs::File, at: u64, bytes: &Range<usize>) -> Result<(), String> {
        use std::os::unix::fs::FileExt;
        // SAFETY: `bytes` is a window's placement inside the arena's mapping — no other held
        // window's bytes meet it, and no lease of it exists before it is ready — so this read is
        // the only reach of these bytes.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(self.arena.buf.base().add(bytes.start), bytes.len())
        };
        file.read_exact_at(dst, at)
            .map_err(|e| format!("a read at byte {at}: {e}"))
    }

    /// A reading thread: take the next window once the arena has its bytes, read it, hand it over.
    fn reader(&self) {
        loop {
            let (k, admitted) = {
                let mut s = self.state();
                loop {
                    if s.failed.is_some() || s.next == s.slots.len() {
                        return;
                    }
                    let k = s.next;
                    if let Some(admitted) = self.admit(&s, k) {
                        s.next += 1;
                        if let Admitted::Read { bytes, .. } = &admitted {
                            s.live.push_back((k, bytes.clone()));
                        }
                        break (k, admitted);
                    }
                    s = self.turn.wait(s).unwrap_or_else(PoisonError::into_inner);
                }
            };
            let read = match admitted {
                Admitted::Read { file, at, bytes } => {
                    self.read(file, at, &bytes).map(|()| Place::Arena(bytes))
                }
                Admitted::InHand(place) => Ok(place),
            };
            let mut s = self.state();
            match read {
                Ok(place) => {
                    s.slots[k] = Slot::Ready {
                        place,
                        left: self.windows[k].2,
                    }
                }
                Err(e) => s.failed = Some(e),
            }
            self.turn.notify_all();
        }
    }
}

/// ⭐ THE READER: the plan's windows read in order on [`READS_IN_FLIGHT`] threads, handed to
/// every rank's stream. Dropping it stops the reads and joins the threads.
pub struct BootReader {
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl BootReader {
    /// Start reading `plan`'s windows, each weight's source (boot order) its `sources` entry and
    /// its elements `elem` bytes wide, into an arena of [`READ_BUDGET_BYTES`]. A file view's file
    /// is opened once.
    ///
    /// # Errors
    /// An open the filesystem refuses, the arena's mapping, or a thread the host will not start.
    pub fn start<T: World>(
        plan: &BootPlan<T>,
        sources: Vec<(HostBytes, usize)>,
    ) -> std::io::Result<Self> {
        Self::start_in(plan, sources, READ_BUDGET_BYTES)
    }

    /// [`Self::start`] into an arena of `budget` bytes, or of the largest file window when that
    /// is larger.
    fn start_in<T: World>(
        plan: &BootPlan<T>,
        sources: Vec<(HostBytes, usize)>,
        budget: usize,
    ) -> std::io::Result<Self> {
        let mut files: HashMap<Arc<Path>, Arc<std::fs::File>> = HashMap::new();
        let mut open = |path: &Path| -> std::io::Result<Arc<std::fs::File>> {
            if let Some(f) = files.get(path) {
                return Ok(Arc::clone(f));
            }
            let f = Arc::new(std::fs::File::open(path)?);
            files.insert(path.into(), Arc::clone(&f));
            Ok(f)
        };
        let sources = sources
            .into_iter()
            .map(|(bytes, elem)| {
                if let HostBytes::View {
                    backing, offset, ..
                } = &bytes
                {
                    return Ok(Source::File {
                        file: open(backing.path())?,
                        offset: *offset as u64,
                        elem,
                    });
                }
                Ok(Source::Memory {
                    bytes: Arc::new(bytes),
                    elem,
                })
            })
            .collect::<std::io::Result<Vec<_>>>()?;
        let windows: Vec<_> = plan
            .windows()
            .iter()
            .map(|w| (w.weight(), w.elems(), w.readers()))
            .collect();
        let arena = Arena::new(
            budget,
            windows
                .iter()
                .filter_map(|(w, elems, _)| match &sources[*w] {
                    Source::File { elem, .. } => Some(elems.len() * elem),
                    Source::Memory { .. } => None,
                }),
        )?;
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                slots: windows.iter().map(|_| Slot::Waiting).collect(),
                next: 0,
                live: VecDeque::new(),
                failed: None,
            }),
            windows,
            sources,
            arena,
            turn: Condvar::new(),
        });
        let threads = (0..READS_IN_FLIGHT)
            .map(|i| {
                let shared = Arc::clone(&shared);
                std::thread::Builder::new()
                    .name(format!("boot-read-{i}"))
                    .spawn(move || shared.reader())
            })
            .collect::<std::io::Result<Vec<_>>>()?;
        Ok(Self { shared, threads })
    }

    /// Window `k`, once read, held by one rank until the lease drops.
    fn acquire(&self, k: usize) -> Result<Lease<'_>, String> {
        let mut s = self.shared.state();
        loop {
            if let Some(e) = &s.failed {
                return Err(e.clone());
            }
            match &s.slots[k] {
                Slot::Ready { place, .. } => {
                    let bytes = match place {
                        // SAFETY: `r` is the window's placement inside the arena's mapping, read
                        // and ready; its bytes are written again only once every lease of it has
                        // dropped (`release`), and this lease borrows them no longer than itself.
                        Place::Arena(r) => unsafe {
                            std::slice::from_raw_parts(
                                self.shared.arena.buf.base().add(r.start),
                                r.len(),
                            )
                        },
                        // SAFETY: the source's bytes live in `Shared` as long as the reader does.
                        Place::InHand(b, r) => unsafe {
                            std::slice::from_raw_parts(b.as_slice().as_ptr().add(r.start), r.len())
                        },
                    };
                    return Ok(Lease {
                        reader: self,
                        k,
                        first: self.shared.windows[k].1.start,
                        bytes,
                    });
                }
                Slot::Done => return Err(format!("read window {k} is already released")),
                Slot::Waiting => {}
            }
            s = self
                .shared
                .turn
                .wait(s)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// One rank is past window `k`: the last one frees it, and the arena's oldest done windows
    /// return their bytes.
    fn release(&self, k: usize) {
        let mut s = self.shared.state();
        let last = match &mut s.slots[k] {
            Slot::Ready { left, .. } => {
                *left -= 1;
                *left == 0
            }
            Slot::Waiting | Slot::Done => false,
        };
        if last {
            s.slots[k] = Slot::Done;
            while let Some(&(old, _)) = s.live.front()
                && matches!(s.slots[old], Slot::Done)
            {
                s.live.pop_front();
            }
            self.shared.turn.notify_all();
        }
    }
}

/// ⭐ ONE RANK'S HOLD OF ONE READ WINDOW — its bytes, borrowed from the reader for as long as the
/// lease lives; dropping it is the rank's release ([`BootReader::release`]), so no window's bytes
/// are reachable past its last reader.
pub struct Lease<'r> {
    reader: &'r BootReader,
    k: usize,
    first: usize,
    bytes: &'r [u8],
}

impl Lease<'_> {
    /// The window as the walk reads it: its source elements from its first on.
    pub fn window(&self) -> Window<'_> {
        Window::new(self.first, self.bytes)
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.reader.release(self.k);
    }
}

impl Drop for BootReader {
    fn drop(&mut self) {
        {
            let mut s = self.shared.state();
            if s.failed.is_none() {
                s.failed = Some("the boot reader stopped".into());
            }
            self.shared.turn.notify_all();
        }
        for t in self.threads.drain(..) {
            // A reader thread that panicked has nothing left to hand over.
            let _ = t.join();
        }
    }
}

/// A checkpoint tensor its boot weight cannot walk, by name: the checkpoint header's one check
/// (the #1094 door) of the tensor's bytes and element against the bake's statement of the weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindRefusal {
    /// The tensor's bytes are not the weight's elements of its element.
    Size { id: u32, bytes: usize, want: usize },
    /// No step makes the weight's device element of the tensor's.
    Element {
        id: u32,
        src: SourceElement,
        step: DeviceStep,
    },
}

impl std::fmt::Display for BindRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Size { id, bytes, want } => write!(
                f,
                "source {id} is {bytes} bytes in the checkpoint, its baked boot weight reads {want}"
            ),
            Self::Element { id, src, step } => write!(
                f,
                "source {id} is a {src:?} checkpoint tensor, which no step makes a {step:?} of"
            ),
        }
    }
}

impl std::error::Error for BindRefusal {}

/// ⭐ EVERY WEIGHT OF THE BOOT BOUND TO ITS CHECKPOINT TENSOR — minted only by
/// [`BootTraversal::bind`], weight by weight in the traversal's own order.
pub struct BoundBoot<T: World> {
    plan: &'static BootPlan<T>,
    /// Per weight, boot order: its bytes and their element width.
    sources: Vec<(HostBytes, usize)>,
    /// `[weight][rank]`: every rank's walk, played over the weight's element.
    walks: Vec<Vec<PlayedWalk<'static>>>,
}

impl<T: World> BootTraversal<T> {
    /// ⭐ THE DOOR: each weight's checkpoint tensor (`source`, its bytes and the element its
    /// header states), bound to the weight — its bytes the weight's elements of that element, and
    /// every rank's walk played over it ([`BindRefusal`] otherwise).
    ///
    /// `source` reads a weight's tensor from the weight's bound source; the bake emits the
    /// traversal and each weight's bound source as one list (`SpyreWeights::superdsc_boot`), so
    /// `bound` holds each weight's, in the traversal's order.
    ///
    /// # Errors
    /// `source`'s, or the refusal, by its message.
    pub fn bind<S>(
        &'static self,
        bound: impl IntoIterator<Item = S>,
        mut source: impl FnMut(&BootWeight<T>, S) -> Result<(HostBytes, SourceElement), String>,
    ) -> Result<BoundBoot<T>, String> {
        let mut sources = Vec::with_capacity(self.weights().len());
        let mut walks = Vec::with_capacity(self.weights().len());
        for (w, s) in self.weights().iter().zip(bound) {
            let (bytes, src) = source(w, s)?;
            let want = w.elems() * src.bytes();
            if bytes.len() != want {
                return Err(BindRefusal::Size {
                    id: w.id(),
                    bytes: bytes.len(),
                    want,
                }
                .to_string());
            }
            let played = w
                .walks()
                .map(|(_, walk)| {
                    walk.play(src).ok_or(BindRefusal::Element {
                        id: w.id(),
                        src,
                        step: walk.step(),
                    })
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?;
            sources.push((bytes, src.bytes()));
            walks.push(played);
        }
        Ok(BoundBoot {
            plan: self.plan(),
            sources,
            walks,
        })
    }
}

impl<T: World> BoundBoot<T> {
    /// ⭐ THE WORLD'S BOOT: the plan's windows read over the bound sources (see
    /// [`BootReader::start`]), one reader every card's boot stream shares. Every rank's feeds,
    /// each weight's in boot order.
    ///
    /// # Errors
    /// The reader's start.
    pub fn start(self) -> std::io::Result<PerRank<T, Vec<WeightFeed>>> {
        let Self {
            plan,
            sources,
            walks,
        } = self;
        let reader = Arc::new(BootReader::start(plan, sources)?);
        Ok(PerRank::from_fn(|r| {
            walks
                .iter()
                .enumerate()
                .map(|(weight, ranks)| WeightFeed {
                    reader: Arc::clone(&reader),
                    walk: ranks[r.get() as usize],
                    pieces: plan.pieces(r, weight),
                })
                .collect()
        }))
    }
}

/// ⭐ ONE RANK'S BOOT OF ONE WEIGHT — what its card's boot stream plays ([`Self::stream`]): its
/// walk and its pieces of the plan, over the reader the world shares. Minted only by
/// [`BoundBoot::start`], rank by rank.
pub struct WeightFeed {
    reader: Arc<BootReader>,
    walk: PlayedWalk<'static>,
    pieces: &'static [Piece],
}

impl WeightFeed {
    /// The device bytes the weight's walk writes.
    pub fn device_bytes(&self) -> usize {
        self.walk.walk().device_bytes()
    }

    /// The weight's stream, from its first device byte.
    pub fn stream(&self) -> WeightStream<'_> {
        WeightStream::new(&self.reader, self.walk, self.pieces)
    }
}

/// ⭐ ONE RANK'S STREAM OF ONE WEIGHT — its walk played over its pieces of the plan, device bytes
/// asked for in ascending order ([`Self::fill`]): each piece's window is leased when the stream
/// reaches it and the lease dropped when the stream moves past it, so a window leaves the reader
/// the moment its last rank is done with it.
pub struct WeightStream<'r> {
    reader: &'r BootReader,
    walk: PlayedWalk<'r>,
    pieces: &'r [Piece],
    /// The piece the stream is in, and the window it holds.
    at: usize,
    held: Option<Lease<'r>>,
    /// A device row cut by a fill's edge, walked whole once.
    row: Vec<u8>,
}

impl<'r> WeightStream<'r> {
    pub fn new(reader: &'r BootReader, walk: PlayedWalk<'r>, pieces: &'r [Piece]) -> Self {
        Self {
            reader,
            walk,
            pieces,
            at: 0,
            held: None,
            row: Vec::new(),
        }
    }

    /// The device bytes the stream writes.
    pub fn device_bytes(&self) -> usize {
        self.walk.walk().device_bytes()
    }

    /// Device bytes `bytes` into `out` (exactly their length), at or past the previous fill's end.
    ///
    /// # Errors
    /// The reader's failure, by its message.
    pub fn fill(&mut self, bytes: Range<usize>, out: &mut [u8]) -> Result<(), String> {
        let rb = self.walk.walk().row_bytes();
        let mut pos = bytes.start;
        while pos < bytes.end {
            let row = pos / rb;
            while self.pieces[self.at].rows().end <= row {
                self.at += 1;
            }
            let piece = self.pieces[self.at].rows();
            // The piece's window, held — the previous lease dropped first when it differs, so
            // its bytes are back in the arena before this one waits on them.
            let win = match self.pieces[self.at].window() {
                None => Window::new(0, &[]),
                Some(k) => {
                    let lease = match self.held.take() {
                        Some(held) if held.k == k => held,
                        held => {
                            drop(held);
                            self.reader.acquire(k)?
                        }
                    };
                    self.held.insert(lease).window()
                }
            };
            let dst = &mut out[pos - bytes.start..];
            if !pos.is_multiple_of(rb) || bytes.end - pos < rb {
                // A row the fill's edge cuts: walked whole, the cut part copied.
                self.row.resize(rb, 0);
                self.walk.fill(win, row, &mut self.row);
                let from = pos - row * rb;
                let n = (rb - from).min(bytes.end - pos);
                dst[..n].copy_from_slice(&self.row[from..from + n]);
                pos += n;
            } else {
                let rows = (bytes.end - pos) / rb;
                let rows = rows.min(piece.end - row);
                self.walk.fill(win, row, &mut dst[..rows * rb]);
                pos += rows * rb;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boot_walk::{BootWalk, FloatSource, PaddedShare};
    use crate::bundle_code::collective::{Rank, TpWorld, ranks};
    use crate::stage_weight::RetileWalk;
    use scratchy_subtile::subtile_ir::SourceShape;
    use scratchy_subtile::tensor_parallel::SourceShard;
    use std::num::NonZeroUsize;

    type W = TpWorld<4>;

    /// Every rank's disk-order gemm walk (stick 128) of an `[n, k]` source under `shard`.
    fn gemm(n: usize, k: usize, shard: SourceShard, step: DeviceStep) -> BootWeight<W> {
        const STK: usize = 128;
        let shape = SourceShape::lit(n as u32, k as u32);
        let (lr, lc) = shard.local_extents::<W>(shape);
        let axes = [
            ((lr / STK) as u64, (STK * lc) as u64),
            (lc as u64, 1),
            (STK as u64, lc as u64),
        ];
        let walks = PerRank::from_fn(|r: Rank<W>| {
            BootWalk::compose(
                shard.share_box(shape, r),
                PaddedShare::new(lr, NonZeroUsize::new(lc).unwrap()),
                RetileWalk { axes: &axes },
                step,
            )
            .unwrap()
        });
        BootWeight::new(0, n * k, walks)
    }

    /// Every rank's stream, all at once on their own threads and filling in uneven chunks,
    /// reads the weights from a file and from bytes in hand, and writes the walk
    /// over the whole source — each window read once, the budget never exceeded.
    #[test]
    fn every_rank_streams_the_whole_walk_from_one_read() {
        streams_every_rank(READ_BUDGET_BYTES);
    }

    /// The same streams through the smallest arena the placement law allows — the largest
    /// window — so the arena wraps and every read waits for older windows' bytes: a placement
    /// over a live window's bytes would corrupt a walk the comparison sees.
    #[test]
    fn every_rank_streams_the_whole_walk_through_a_wrapping_arena() {
        streams_every_rank(1);
    }

    fn streams_every_rank(budget: usize) {
        let bf16 = DeviceStep::Sen16 { fold: None };
        let weights = vec![
            gemm(1024, 8192, SourceShard::Cols, DeviceStep::Fp8),
            gemm(1024, 4096, SourceShard::Rows, bf16),
            gemm(512, 512, SourceShard::Whole, DeviceStep::Fp8),
        ];
        let elements = [
            SourceElement::Fp8,
            SourceElement::Float(FloatSource::Bf16),
            SourceElement::Fp8,
        ];
        let sizes = [1024 * 8192, 1024 * 4096 * 2, 512 * 512];
        // A file of an unaligned header and the first two weights, the third in hand.
        let head = 4096 + 136;
        let bytes: Vec<u8> = (0..head + sizes[0] + sizes[1])
            .map(|i| ((i * 2654435761usize) >> 13) as u8)
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shard.safetensors");
        std::fs::write(&path, &bytes).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let map = Arc::new(unsafe { memmap2::Mmap::map(&file) }.unwrap());
        let alloc = crate::allocator::SpyreAllocator::new();
        scratchy_tensors::DeviceAllocator::register_mmap(&alloc, &path, Arc::clone(&map)).unwrap();
        let mut alloc = alloc;
        let mut view = |at: usize, len: usize| unsafe {
            scratchy_tensors::DeviceAllocator::alloc_and_copy_host(
                &mut alloc,
                map.as_ptr().add(at),
                len,
            )
            .unwrap()
            .ptr()
        };
        let p0 = view(head, sizes[0]);
        let p1 = view(head + sizes[0], sizes[1]);
        let third: Vec<u8> = (0..sizes[2]).map(|i| (i * 7) as u8).collect();
        let srcs = [
            bytes[head..head + sizes[0]].to_vec(),
            bytes[head + sizes[0]..].to_vec(),
            third.clone(),
        ];
        let sources = vec![
            alloc.share(p0, sizes[0]).unwrap(),
            alloc.share(p1, sizes[1]).unwrap(),
            HostBytes::Owned(third),
        ];
        let boot: &'static BootTraversal<W> =
            Box::leak(Box::new(BootTraversal::new(weights).unwrap()));
        let bound = boot
            .bind(sources.into_iter().zip(elements), |_, src| Ok(src))
            .unwrap();
        assert!(matches!(bound.sources[0].0, HostBytes::View { .. }));
        let BoundBoot {
            plan,
            sources,
            walks,
        } = bound;
        let reader = BootReader::start_in(plan, sources, budget).unwrap();
        std::thread::scope(|scope| {
            for r in ranks::<W>() {
                let (reader, walks, srcs) = (&reader, &walks, &srcs);
                scope.spawn(move || {
                    for (w, ranks) in walks.iter().enumerate() {
                        let walk = ranks[r.get() as usize];
                        let mut want = vec![0u8; walk.walk().device_bytes()];
                        walk.fill(Window::new(0, &srcs[w]), 0, &mut want);
                        let mut got = vec![0u8; walk.walk().device_bytes()];
                        let mut s = WeightStream::new(reader, walk, plan.pieces(r, w));
                        let (mut at, mut step) = (0, 1000 + 777 * r.get() as usize);
                        while at < got.len() {
                            let end = (at + step).min(got.len());
                            s.fill(at..end, &mut got[at..end]).unwrap();
                            at = end;
                            step = step * 3 % 70_001 + 1;
                        }
                        drop(s);
                        assert_eq!(got, want, "rank {} weight {w}", r.get());
                    }
                });
            }
        });
        let s = reader.shared.state();
        assert!(s.failed.is_none(), "{:?}", s.failed);
        assert!(s.live.is_empty(), "every window returned");
        assert!(s.slots.iter().all(|x| matches!(x, Slot::Done)));
    }

    /// The door binds a tensor only of the weight's elements of an element its step makes the
    /// device element of: a short tensor and an fp8 tensor for a SEN169 weight are refused by
    /// name.
    #[test]
    fn the_door_refuses_a_tensor_its_weight_cannot_walk() {
        let boot: &'static BootTraversal<W> = Box::leak(Box::new(
            BootTraversal::new(vec![gemm(
                256,
                256,
                SourceShard::Whole,
                DeviceStep::Sen16 { fold: None },
            )])
            .unwrap(),
        ));
        let bind = |bytes: usize, src| {
            boot.bind([(HostBytes::Owned(vec![0; bytes]), src)], |_, s| Ok(s))
                .err()
        };
        let bf16 = SourceElement::Float(FloatSource::Bf16);
        assert_eq!(
            bind(256 * 256, bf16),
            Some(
                BindRefusal::Size {
                    id: 0,
                    bytes: 256 * 256,
                    want: 256 * 256 * 2
                }
                .to_string()
            )
        );
        assert_eq!(
            bind(256 * 256, SourceElement::Fp8),
            Some(
                BindRefusal::Element {
                    id: 0,
                    src: SourceElement::Fp8,
                    step: DeviceStep::Sen16 { fold: None }
                }
                .to_string()
            )
        );
        assert_eq!(bind(256 * 256 * 2, bf16), None);
    }
}
