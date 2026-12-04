// SPDX-License-Identifier: Apache-2.0
//! ⭐ A LOAD-TIME CONSTANT'S BYTES, AS THE BAKE DERIVED THEM — `static` data in the binary.
//!
//! A session's load-time tables ([`crate::wiring::BakedLoadConst`]) and its KV pool's statics
//! ([`crate::wiring::BakedPagedStep::statics`]) are pure functions of compile-time integers. The bake
//! runs their derivations ([`crate::wiring::LoadConst::card_bytes`],
//! [`crate::paged_step::card_statics`]) and emits the bytes here. A session copies them into its
//! staging carrier; nothing derives them at load.
//!
//! ⭐ AN IMAGE IS ITS DISTINCT ROWS AND THE ORDER THEY REPEAT IN. The tables are row-structured,
//! so the bake interns every stick-wide row it derives and spells each image as runs over those
//! rows. The binary carries each distinct row once, never the expanded tables (the expansion-cost
//! rule [`crate::wiring::Wiring::rope_class_hds`] states). [`ConstImage::write_into`] is a copy,
//! not a decode, and the image's length is a `const`.

/// One run of an image: rows `first .. first + len` of the image's row list, laid out `times`
/// times, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowRun {
    pub first: u32,
    pub len: u32,
    pub times: u32,
}

/// ⭐ A CONSTANT'S BYTES — `rows` (each a reference to a `static` the bake interned) laid out by
/// `runs`. Built only by [`Self::baked`], a `const fn` that proves every run names rows the list
/// holds. A malformed image fails the build of the crate that bakes it.
#[derive(Debug, PartialEq, Eq)]
pub struct ConstImage {
    rows: &'static [&'static [u8]],
    runs: &'static [RowRun],
    len: usize,
}

impl ConstImage {
    /// The image `runs` lays out over `rows`, with its byte length summed at build.
    pub const fn baked(rows: &'static [&'static [u8]], runs: &'static [RowRun]) -> Self {
        let mut len = 0usize;
        let mut r = 0;
        while r < runs.len() {
            let run = runs[r];
            assert!(
                run.len > 0 && run.times > 0,
                "a const image's run lays out at least one row at least once"
            );
            assert!(
                (run.first as usize) + (run.len as usize) <= rows.len(),
                "a const image's run names rows its row list holds"
            );
            let mut span = 0usize;
            let mut i = run.first as usize;
            while i < (run.first + run.len) as usize {
                span += rows[i].len();
                i += 1;
            }
            len += span * run.times as usize;
            r += 1;
        }
        Self { rows, runs, len }
    }

    /// The image's byte length.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the image holds no bytes.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The image copied into a fresh host mapping — a session's staging carrier. Its pages go back
    /// to the kernel when the carrier drops after the boot wave, so none stay in the heap.
    ///
    /// # Errors
    /// [`crate::host_buf::HostBufError`] when the kernel refuses the mapping.
    pub fn mapped(&self) -> Result<crate::host_buf::HostBuf, crate::host_buf::HostBufError> {
        let mut buf = crate::host_buf::HostBuf::zeroed(self.len)?;
        self.write_into(&mut buf);
        Ok(buf)
    }

    /// Copy the image into `dst`, which the caller sized at exactly [`Self::len`] bytes.
    pub fn write_into(&self, dst: &mut [u8]) {
        let mut at = 0usize;
        for run in self.runs {
            let span = &self.rows[run.first as usize..(run.first + run.len) as usize];
            for _ in 0..run.times {
                for row in span {
                    dst[at..at + row.len()].copy_from_slice(row);
                    at += row.len();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static ROW_A: [u8; 4] = [1, 2, 3, 4];
    static ROW_B: [u8; 2] = [9, 8];
    static IMG: ConstImage = ConstImage::baked(
        &[&ROW_A, &ROW_B],
        &[
            RowRun {
                first: 1,
                len: 1,
                times: 2,
            },
            RowRun {
                first: 0,
                len: 2,
                times: 3,
            },
        ],
    );

    /// An image is its runs over its rows, in order, and its `const` length is the bytes it
    /// writes.
    #[test]
    fn an_image_writes_its_runs_in_order() {
        assert_eq!(IMG.len(), 2 * 2 + 3 * 6);
        let mut dst = vec![0u8; IMG.len()];
        IMG.write_into(&mut dst);
        let want: Vec<u8> = [&ROW_B[..], &ROW_B]
            .into_iter()
            .chain([&ROW_A[..], &ROW_B].repeat(3))
            .flatten()
            .copied()
            .collect();
        assert_eq!(dst, want);
    }
}
