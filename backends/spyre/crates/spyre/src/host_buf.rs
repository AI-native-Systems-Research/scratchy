// SPDX-License-Identifier: Apache-2.0
//! The ONE host mapping type: page-aligned, born zero, its pages returned at drop.

/// ⭐ A HOST BUFFER THE ALLOCATOR NEVER SEES — `len` logical bytes on a page-aligned
/// anonymous mapping, whose [`Drop`] munmaps, so the pages leave with the value and
/// never rest in an allocator arena. Two fronts consume it: the card's staging
/// shadows (a weight's host side, sent once at boot or refilled per step — see
/// `HostShadow` in the card runtime) and the load's weight carriers (a value born
/// in the boot wave, read once by staging, dead after its send — the wave's bytes
/// die into mappings, not arenas, so the wave leaves no resident residue behind).
///
/// Page alignment is not decoration: the card's pre-mapped H2D door
/// (`Stream::pin_h2d`), and that door's recipe — the vendor's own, stated where
/// `DmaBuf::setup_dma_buf` skips its shadow copy for a caller-supplied iova — is an
/// IOMMU-page-ALIGNED, fully-populated host buffer. A `Vec`'s pointer is the
/// allocator's to place (glibc's huge blocks come back 16 B into their mapping), so
/// alignment cannot be asked of one; `mmap` gives it by construction.
///
/// The huge-page advice is not decoration either: the IOMMU pin that a pre-mapped
/// send rides walks the buffer's backing pages, and VFIO pins at the backing page's
/// granularity — 4 KiB anonymous pages pin at 1.3-2.4 GB/s where THP-backed ones
/// pin at 288 GB/s (card-measured, `h2d_streams_probe`, 2026-11-10), so a 2.5 GiB
/// weight shadow pins in ~10 ms THP-backed or over a second not. The pod's THP
/// defrag mode is `madvise`, so an un-advised mapping's huge pages are best-effort;
/// [`advise_huge_pages`] is what makes them reliable. Population is the writer's
/// own job: staged bytes are faulted by the staging walk's writes, and a boot send
/// carries only that staged prefix — the pad extents past it are never faulted at
/// all (the device fills its side of them).
///
/// `len` is the LOGICAL length (the byte count every reader sees through `Deref`);
/// the mapping itself is [`pages_of`]` (len)` — the page-rounded extent, whose tail
/// bytes past `len` read as zeros (anonymous `mmap` semantics) and are nobody's to
/// write. The invariant `len == 0` ⟺ "never mapped" (a dangling pointer) is what
/// [`Drop`] and [`HostBuf::resize`] both rest on.
#[derive(Debug)]
pub struct HostBuf {
    ptr: std::ptr::NonNull<u8>,
    len: usize,
}

/// A host buffer's page-rounded extent — the size actually mapped for `len` logical
/// bytes. The host page law's ONE statement is [`scratchy_spyre_bundle::page_cover`];
/// this is its spelling in `usize`, the width every caller here works in.
fn pages_of(len: usize) -> usize {
    scratchy_spyre_bundle::page_cover(len as u64) as usize
}

/// Why a host buffer could not be made: the kernel's errno, by stage. The errno is
/// the CODE it is (`raw_os_error`), not a rich error value — a code is cloneable and
/// comparable, and every reader only prints it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostBufError {
    /// `mmap` refused the allocation.
    Map { errno: i32 },
    /// `mremap` refused the growth. Linux only: other targets grow by copy, which
    /// cannot fail this way, so the variant does not exist there.
    #[cfg(target_os = "linux")]
    Remap { errno: i32 },
}

impl HostBufError {
    /// The failing syscall's own errno — `errno` at the call it failed.
    fn last_errno() -> i32 {
        std::io::Error::last_os_error().raw_os_error().unwrap_or(-1)
    }
}

impl std::fmt::Display for HostBufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Map { errno } => write!(
                f,
                "mmap refused the host shadow: {}",
                std::io::Error::from_raw_os_error(*errno)
            ),
            #[cfg(target_os = "linux")]
            Self::Remap { errno } => write!(
                f,
                "mremap refused the host shadow's growth: {}",
                std::io::Error::from_raw_os_error(*errno)
            ),
        }
    }
}

impl std::error::Error for HostBufError {}

/// `MADV_HUGEPAGE` over a mapping we own — see [`HostBuf`]'s doc for the pin-rate
/// law that makes this load-bearing. Best-effort BY NATURE (it is an advice): a
/// kernel without THP refuses it, and the buffer is still correct — only the pin's
/// rate suffers, which the refusal line names when it happens.
#[cfg(target_os = "linux")]
fn advise_huge_pages(ptr: *mut std::ffi::c_void, mapped: usize) {
    // SAFETY: `ptr`/`mapped` are our own live mapping (every caller passes a buffer
    // this module mmap'd), and `madvise` reads only the VMA metadata.
    unsafe {
        if libc::madvise(ptr, mapped, libc::MADV_HUGEPAGE) != 0 {
            let errno = std::io::Error::last_os_error();
            tracing::debug!(
                "MADV_HUGEPAGE refused ({errno}) — the shadow's pages will pin at 4 KiB \
                    granularity"
            );
        }
    }
}

/// Only Linux has `MADV_HUGEPAGE`, and only Linux drives a card — a shadow on any
/// other target exists for cardless tests and is never pinned.
#[cfg(not(target_os = "linux"))]
fn advise_huge_pages(_ptr: *mut std::ffi::c_void, _mapped: usize) {}

// SAFETY (both): the buffer is plain anonymous memory with no thread affinity — the
// same statement `RaiiBuffer` makes for the vendor's own aligned host buffers
// (`flex_rs::host_interface`), and the reason a `Vec<u8>` payload was `Send` and
// `Sync` too.
unsafe impl Send for HostBuf {}
unsafe impl Sync for HostBuf {}

impl HostBuf {
    /// The empty buffer — no mapping at all. A staging shadow is sized by the walk
    /// that fills it; every other construction site of an empty one is a slot
    /// awaiting that.
    pub const fn empty() -> Self {
        Self {
            ptr: std::ptr::NonNull::dangling(),
            len: 0,
        }
    }

    /// A page-aligned, zero-filled buffer of `len` bytes. "Zero-filled" is the
    /// mapping's own semantics (anonymous `mmap` reads as zeros until written), so
    /// nothing is memset: a writer faults the pages it touches, and every other
    /// page faults at the write that first touches it — the kernel zeroes each page
    /// exactly once, on first touch, either way.
    pub fn zeroed(len: usize) -> Result<Self, HostBufError> {
        if len == 0 {
            return Ok(Self::empty());
        }
        let mapped = pages_of(len);
        // SAFETY: a nonzero page count, no file, no fixed address — `mmap` has no
        // preconditions left to violate, and the return is checked against `MAP_FAILED`.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mapped,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(HostBufError::Map {
                errno: HostBufError::last_errno(),
            });
        }
        advise_huge_pages(ptr, mapped);
        Ok(Self {
            // SAFETY: `mmap` succeeded, so the pointer is non-null.
            ptr: unsafe { std::ptr::NonNull::new_unchecked(ptr.cast()) },
            len,
        })
    }

    /// `Vec::resize(new_len, 0)`'s contract on this buffer: grow with born-zero
    /// tail bytes, shrink by dropping them. Growth on Linux is `mremap` — the
    /// kernel moves the pages, so a buffer grown by an alignment pad does not copy
    /// 2 GiB to add 2 MiB (the allocator's own `realloc` plays the same trick for
    /// its mmap'd blocks); other targets grow by copy, and never run on a card
    /// anyway.
    pub fn resize(&mut self, new_len: usize) -> Result<(), HostBufError> {
        if new_len == self.len {
            return Ok(());
        }
        if self.len == 0 || new_len == 0 {
            // An empty buffer holds no mapping to keep, and a resize to empty drops
            // the mapping outright — either way the result is a fresh buffer
            // carrying the old prefix where one exists.
            let mut next = Self::zeroed(new_len)?;
            let keep = self.len.min(new_len);
            if keep > 0 {
                next[..keep].copy_from_slice(&self[..keep]);
            }
            *self = next;
            return Ok(());
        }
        let old_mapped = pages_of(self.len);
        let new_mapped = pages_of(new_len);
        #[cfg(target_os = "linux")]
        {
            // SAFETY: `ptr`/`old_mapped` are this buffer's own live mapping;
            // `MREMAP_MAYMOVE` is the only flag, and the return is checked against
            // `MAP_FAILED`.
            let grown = unsafe {
                libc::mremap(
                    self.ptr.as_ptr().cast(),
                    old_mapped,
                    new_mapped,
                    libc::MREMAP_MAYMOVE,
                )
            };
            if grown == libc::MAP_FAILED {
                return Err(HostBufError::Remap {
                    errno: HostBufError::last_errno(),
                });
            }
            // SAFETY: `mremap` succeeded, so the pointer is non-null.
            self.ptr = unsafe { std::ptr::NonNull::new_unchecked(grown.cast()) };
            // The moved mapping carries its VMA flags, but the grown tail is new —
            // advise the whole range again so it is covered either way.
            advise_huge_pages(grown, new_mapped);
        }
        #[cfg(not(target_os = "linux"))]
        {
            let mut next = Self::zeroed(new_len)?;
            let keep = self.len.min(new_len);
            next[..keep].copy_from_slice(&self[..keep]);
            *self = next;
            let _ = (old_mapped, new_mapped);
        }
        self.len = new_len;
        Ok(())
    }

    /// ⭐ THE MAPPING ITSELF — the buffer's whole page cover ([`pages_of`]` of its
    /// `len`): its `len` bytes, then the mapping's own zeros to the next page.
    /// Every host→device send takes its bytes off it, at a window the host page law
    /// states (the page cover of a staged prefix), and the region it lands in is
    /// allocated at that same law — so a send's window is a window of this slice by
    /// construction.
    pub fn mapped(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `ptr` names our own mapping of `pages_of(len)` bytes, uniquely
            // held; the bytes past `len` are the mapping's own zeros, read and never
            // written here.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), pages_of(self.len)) }
        }
    }

    /// ⭐ THE PAGE COVER OF A STAGED PREFIX, off the mapping itself: the first
    /// `staged` bytes and the zeros past them to the next page. `staged` is a
    /// cursor a staging split carved out of this buffer, so it is at most `len`;
    /// the mapping is [`pages_of`]`(len)` long and reads as zeros past `len`, so
    /// the cover is inside it.
    pub fn page_prefix(&self, staged: usize) -> &[u8] {
        &self.mapped()[..pages_of(staged)]
    }
}

impl std::ops::Deref for HostBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `ptr` names our own mapping of at least `len` bytes, uniquely held.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }
}

impl std::ops::DerefMut for HostBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: as `Deref`, and uniquely held through `&mut self`.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        if self.len == 0 {
            return;
        }
        // SAFETY: `ptr`/`pages_of(len)` are this buffer's own live mapping — the
        // invariant `len == 0` ⟺ never-mapped is what makes the guard sufficient.
        unsafe { libc::munmap(self.ptr.as_ptr().cast(), pages_of(self.len)) };
    }
}

impl<const N: usize> scratchy_subtile::tensor_parallel::SliceSink<[u8; N]> for HostBuf {
    type Error = HostBufError;
    fn zeroed(len: usize) -> Result<Self, Self::Error> {
        Self::zeroed(len * N)
    }
    fn write(&mut self, at: usize, run: &[[u8; N]]) {
        // The elements are the bytes, little-endian and unaligned-safe by the
        // trait's own contract: `run` is a range of the source's `[u8; N]` chunks.
        let bytes = run.as_flattened();
        self[at * N..at * N + bytes.len()].copy_from_slice(bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The host page law's own width, for extents the tests state in pages.
    const HOST_PAGE: usize = scratchy_spyre_bundle::HOST_PAGE_BYTES as usize;

    /// A buffer maps whole pages, reads born-zero past nothing, and unmaps at
    /// drop — `pages_of` is the mapping's extent, the only `usize` the type states.
    #[test]
    fn a_buffer_maps_whole_pages_and_reads_zero() {
        let mut b = HostBuf::zeroed(3 * HOST_PAGE + 100).expect("mmap of a few pages");
        assert_eq!(pages_of(b.len()), 4 * HOST_PAGE);
        assert_eq!(b.len(), 3 * HOST_PAGE + 100);
        assert!(b.iter().all(|&x| x == 0), "anonymous mmap reads as zeros");
        b[..HOST_PAGE].copy_from_slice(&[7u8; HOST_PAGE]);
        assert_eq!(&b[..8], &[7u8; 8]);
        assert_eq!(b[HOST_PAGE], 0, "the write faults only its own pages");
    }

    /// Growth is born-zero at the tail and shrink drops the tail — the
    /// `Vec::resize(n, 0)` contract on a mapping.
    #[test]
    fn resize_grows_born_zero_and_shrinks() {
        let mut b = HostBuf::zeroed(HOST_PAGE).expect("mmap of a page");
        b[..].copy_from_slice(&[9u8; HOST_PAGE]);
        b.resize(2 * HOST_PAGE).expect("mremap growth");
        assert_eq!(b.len(), 2 * HOST_PAGE);
        assert_eq!(&b[..8], &[9u8; 8], "the prefix moves with the mapping");
        assert_eq!(b[HOST_PAGE], 0, "the grown tail is born zero");
        b.resize(HOST_PAGE / 2).expect("shrink");
        assert_eq!(b.len(), HOST_PAGE / 2);
    }

    /// The sink form: the same shares a `Vec` cut produces, on mappings.
    #[test]
    fn the_sink_writes_the_same_shares_a_vec_cut_does() {
        use scratchy_subtile::tensor_parallel::{
            SourceShard, slice_source_all_ranks, slice_source_all_ranks_into,
        };
        type W = scratchy_tp_world::TpWorld<4>;
        let rows = 8;
        let cols = 12;
        let full: Vec<[u8; 2]> = (0..rows * cols)
            .map(|i| [(i % 251) as u8, (i / 251) as u8])
            .collect();
        let shape = scratchy_subtile::subtile_ir::SourceShape::lit(rows as u32, cols as u32);
        for shard in [
            SourceShard::Whole,
            SourceShard::Partial,
            SourceShard::Rows,
            SourceShard::Cols,
            SourceShard::ColBlocks {
                block: std::num::NonZero::new(4).unwrap(),
            },
            SourceShard::RowBlocks {
                block: std::num::NonZero::new(3).unwrap(),
            },
        ] {
            let want = slice_source_all_ranks::<[u8; 2], W>(&full, shape, shard);
            let got = slice_source_all_ranks_into::<[u8; 2], W, HostBuf>(&full, shape, shard)
                .expect("mmap of a share");
            for (r, (w, g)) in want.iter().zip(got.iter()).enumerate() {
                assert_eq!(
                    g.len(),
                    w.len() * 2,
                    "rank {r}: the mapping holds the share's whole extent"
                );
                assert_eq!(&g[..], w.as_flattened(), "rank {r}, {shard:?}");
            }
        }
    }
}
