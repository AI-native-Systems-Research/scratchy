// SPDX-License-Identifier: Apache-2.0
//! ⭐ THE BOOT READER — the read plan's windows ([`BootPlan`]) read once each, in plan order, from
//! the checkpoint's files into host windows every card's boot stream shares.
//!
//! A window is read into its own buffer, walked by every rank that reads it ([`WeightStream`])
//! and dropped when the last of them is past it. The bytes the process holds at once are the
//! reads in flight and the windows a slower card has yet to walk, within [`READ_BUDGET_BYTES`].
//! The reads go through the page cache: a checkpoint already cached is read from memory, and one
//! that is not is read from the filesystem once, every byte of it, whatever the cache can keep.
//! A source that is not a file view (a buffer the load built) is a window already in hand.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use crate::allocator::HostBytes;
use crate::boot_plan::{BootPlan, BootTraversal, BootWeight, Piece};
use crate::boot_walk::{DeviceStep, PlayedWalk, SourceElement, Window};
use crate::bundle_code::collective::{PerRank, World};
use crate::host_buf::HostBuf;

/// The source bytes the reader may hold at once — reads in flight and windows not yet walked by
/// every rank — a hand-tuned constant, sized to the boot's peak-RSS target. A window larger than
/// the budget is read alone.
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

/// One window's bytes once read: the read's buffer, or the bytes in hand.
enum Held {
    Read(HostBuf),
    Memory(Arc<HostBytes>),
}

/// ⭐ ONE WINDOW AS A STREAM HOLDS IT — its source elements' bytes, kept alive while held.
#[derive(Clone)]
pub struct ReadWindow {
    held: Arc<Held>,
    elems: Range<usize>,
    elem: usize,
}

impl ReadWindow {
    /// The window as the walk reads it: its source elements from its first on.
    pub fn window(&self) -> Window<'_> {
        let len = self.elems.len() * self.elem;
        let bytes = match &*self.held {
            Held::Read(buf) => &buf[..len],
            Held::Memory(b) => {
                let at = self.elems.start * self.elem;
                &b.as_slice()[at..at + len]
            }
        };
        Window::new(self.elems.start, bytes)
    }
}

/// One window's state in the reader.
enum Slot {
    /// Not read yet.
    Waiting,
    /// A read is in flight.
    Reading,
    /// Read: its bytes, the budget they hold, and the ranks still to walk it.
    Ready {
        win: ReadWindow,
        bytes: usize,
        left: u32,
    },
    /// Every rank that reads it is past it.
    Done,
}

struct State {
    slots: Vec<Slot>,
    next: usize,
    held: usize,
    failed: Option<String>,
}

struct Shared {
    /// Per window, in read order: its weight's source and its source elements.
    windows: Vec<(usize, Range<usize>, u32)>,
    sources: Vec<Source>,
    state: Mutex<State>,
    turn: Condvar,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The bytes a window's read holds: its elements', or nothing for bytes in hand.
    fn cost(&self, k: usize) -> usize {
        let (w, elems, _) = &self.windows[k];
        match &self.sources[*w] {
            Source::File { elem, .. } => elems.len() * elem,
            Source::Memory { .. } => 0,
        }
    }

    /// Read window `k`.
    fn read(&self, k: usize) -> Result<ReadWindow, String> {
        use std::os::unix::fs::FileExt;
        let (w, elems, _) = &self.windows[k];
        match &self.sources[*w] {
            Source::File { file, offset, elem } => {
                let at = *offset + (elems.start * *elem) as u64;
                let mut buf = HostBuf::zeroed(elems.len() * *elem)
                    .map_err(|e| format!("a read window: {e}"))?;
                file.read_exact_at(&mut buf, at)
                    .map_err(|e| format!("a read at byte {at}: {e}"))?;
                Ok(ReadWindow {
                    held: Arc::new(Held::Read(buf)),
                    elems: elems.clone(),
                    elem: *elem,
                })
            }
            Source::Memory { bytes, elem } => Ok(ReadWindow {
                held: Arc::new(Held::Memory(Arc::clone(bytes))),
                elems: elems.clone(),
                elem: *elem,
            }),
        }
    }

    /// A reading thread: take the next window when the budget admits it, read it, hand it over.
    fn reader(&self) {
        loop {
            let (k, bytes) = {
                let mut s = self.state();
                loop {
                    if s.failed.is_some() || s.next == s.slots.len() {
                        return;
                    }
                    let bytes = self.cost(s.next);
                    if s.held == 0 || s.held + bytes <= READ_BUDGET_BYTES {
                        let k = s.next;
                        s.next += 1;
                        s.held += bytes;
                        s.slots[k] = Slot::Reading;
                        break (k, bytes);
                    }
                    s = self.turn.wait(s).unwrap_or_else(PoisonError::into_inner);
                }
            };
            let read = self.read(k);
            let mut s = self.state();
            match read {
                Ok(win) => {
                    s.slots[k] = Slot::Ready {
                        win,
                        bytes,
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
    /// its elements `elem` bytes wide. A file view's file is opened once.
    ///
    /// # Errors
    /// An open the filesystem refuses, or a thread the host will not start.
    pub fn start<T: World>(
        plan: &BootPlan<T>,
        sources: Vec<(HostBytes, usize)>,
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
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                slots: windows.iter().map(|_| Slot::Waiting).collect(),
                next: 0,
                held: 0,
                failed: None,
            }),
            windows,
            sources,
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

    /// Window `k`, once read.
    fn acquire(&self, k: usize) -> Result<ReadWindow, String> {
        let mut s = self.shared.state();
        loop {
            if let Some(e) = &s.failed {
                return Err(e.clone());
            }
            match &s.slots[k] {
                Slot::Ready { win, .. } => return Ok(win.clone()),
                Slot::Done => return Err(format!("read window {k} is already released")),
                Slot::Waiting | Slot::Reading => {}
            }
            s = self
                .shared
                .turn
                .wait(s)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// One rank is past window `k`: the last one returns its bytes to the budget.
    fn release(&self, k: usize) {
        let mut s = self.shared.state();
        let freed = match &mut s.slots[k] {
            Slot::Ready { left, bytes, .. } => {
                *left -= 1;
                (*left == 0).then_some(*bytes)
            }
            Slot::Waiting | Slot::Reading | Slot::Done => None,
        };
        if let Some(bytes) = freed {
            s.slots[k] = Slot::Done;
            s.held -= bytes;
            self.shared.turn.notify_all();
        }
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
/// asked for in ascending order ([`Self::fill`]): each piece's window is acquired when the stream
/// reaches it and released when the stream moves past it, so a window leaves the reader the
/// moment its last rank is done with it.
pub struct WeightStream<'r> {
    reader: &'r BootReader,
    walk: PlayedWalk<'r>,
    pieces: &'r [Piece],
    /// The piece the stream is in, and its window while held.
    at: usize,
    held: Option<(usize, ReadWindow)>,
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

    /// The window piece `p` reads, held — the previous one released when it differs.
    fn window_of(&mut self, p: usize) -> Result<Option<ReadWindow>, String> {
        let Some(k) = self.pieces[p].window() else {
            return Ok(None);
        };
        match &self.held {
            Some((h, win)) if *h == k => return Ok(Some(win.clone())),
            Some((h, _)) => self.reader.release(*h),
            None => {}
        }
        let win = self.reader.acquire(k)?;
        self.held = Some((k, win.clone()));
        Ok(Some(win))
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
            let win = self.window_of(self.at)?;
            let win = win.as_ref().map_or(Window::new(0, &[]), ReadWindow::window);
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

impl Drop for WeightStream<'_> {
    /// The stream's last window returns when the stream ends.
    fn drop(&mut self) {
        if let Some((k, _)) = self.held.take() {
            self.reader.release(k);
        }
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
        let reader = BootReader::start(plan, sources).unwrap();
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
        assert_eq!(s.held, 0, "every window returned");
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
