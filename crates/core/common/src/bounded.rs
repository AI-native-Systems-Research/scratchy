// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! ⭐ STORES THAT HOLD AT MOST THEIR BOUND. A [`Bounded`] takes all its room once, when it is made,
//! from the [`Bound`] of the fact that limits its writes, and has no way to grow. A write past its
//! bound is a slice-index panic, the same as any write past a slice's end. Its room is taken, not
//! written: a page of it is touched only when an element is written there, so a bound that covers a
//! whole window costs memory only for what its store holds.

use std::fmt;
use std::ops::{Deref, DerefMut};

/// The most elements a [`Bounded`] holds. It is minted where the fact that stops the store's writes
/// is known, and the doc at that site names the fact.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bound(usize);

impl Bound {
    /// At most `elements`.
    pub const fn new(elements: usize) -> Self {
        Self(elements)
    }

    /// How many elements this bound allows.
    pub const fn get(self) -> usize {
        self.0
    }
}

/// A list of at most [`Bound`] elements, in one allocation made with the list: a `Vec` whose
/// capacity is exactly the bound (`Vec::with_capacity` makes it so). `push`, `extend_from_slice`
/// and `retain` write within that allocation, and nothing reallocates it: a write first takes its
/// slots from the room's unwritten slice, which panics past the room's end. It reads as the slice
/// of the elements it holds.
pub struct Bounded<T> {
    slots: Vec<T>,
}

impl<T: Copy> Bounded<T> {
    /// An empty list with room for `bound` elements.
    pub fn new(bound: Bound) -> Self {
        Self {
            slots: Vec::with_capacity(bound.0),
        }
    }

    /// Appends `value`.
    pub fn push(&mut self, value: T) {
        self.extend_from_slice(&[value]);
    }

    /// Appends `values`, in order.
    pub fn extend_from_slice(&mut self, values: &[T]) {
        // The slots they land in, from the room not yet written: past the room's end, a slice-index
        // panic, so the `Vec` below always has the capacity and never reallocates.
        let _ = &self.slots.spare_capacity_mut()[..values.len()];
        self.slots.extend_from_slice(values);
    }

    /// Keeps, in order, only the elements `keep` accepts.
    pub fn retain(&mut self, keep: impl FnMut(&T) -> bool) {
        self.slots.retain(keep);
    }

    /// Holds `values`, written from the first element where it differs from them: a list that
    /// already starts with them writes only what follows, and one that holds them writes nothing.
    pub fn write_over(&mut self, values: &[T])
    where
        T: PartialEq,
    {
        let same = (self.slots.iter().zip(values))
            .take_while(|(held, value)| held == value)
            .count();
        self.slots.truncate(same);
        if same < values.len() {
            self.extend_from_slice(&values[same..]);
        }
    }

    /// Holds `values` and nothing else, in order: how many is the iterator's own length, never a
    /// count beside it.
    pub fn refill(&mut self, values: impl ExactSizeIterator<Item = T>) {
        self.slots.clear();
        // As `extend_from_slice`: the slots they land in come from the room not yet written.
        let _ = &self.slots.spare_capacity_mut()[..values.len()];
        self.slots.extend(values);
    }
}

impl<T> Bounded<T> {
    /// The room this list was made with.
    pub fn bound(&self) -> Bound {
        Bound(self.slots.capacity())
    }

    /// Removes every element. The room stays.
    pub fn clear(&mut self) {
        self.slots.clear();
    }

    /// Keeps the first `len` elements. The room stays.
    pub fn truncate(&mut self, len: usize) {
        self.slots.truncate(len);
    }

    /// The elements this list holds.
    pub fn as_slice(&self) -> &[T] {
        &self.slots
    }
}

impl<T> Deref for Bounded<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> DerefMut for Bounded<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.slots
    }
}

/// A clone has the same room as the original, and writes only the elements it holds.
impl<T: Copy> Clone for Bounded<T> {
    fn clone(&self) -> Self {
        let mut clone = Self::new(self.bound());
        clone.extend_from_slice(self);
        clone
    }
}

impl<T: fmt::Debug> fmt::Debug for Bounded<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_slice(), f)
    }
}

/// Lists are equal when they hold the same elements, whatever their room.
impl<T: PartialEq> PartialEq for Bounded<T> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Eq> Eq for Bounded<T> {}

impl<T: PartialEq> PartialEq<[T]> for Bounded<T> {
    fn eq(&self, other: &[T]) -> bool {
        self.as_slice() == other
    }
}

impl<T: PartialEq> PartialEq<Vec<T>> for Bounded<T> {
    fn eq(&self, other: &Vec<T>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: PartialEq> PartialEq<Bounded<T>> for Vec<T> {
    fn eq(&self, other: &Bounded<T>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<'a, T> IntoIterator for &'a Bounded<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// A run of a step's rows — of its tokens, positions and the hidden rows its forward leaves, one a
/// row — minted only inside the step's rows ([`Self::within`]): every buffer of a step's rows is
/// sized for its bucket, which holds them all, so the run lies in each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepRun {
    start: u32,
    len: u32,
}

impl StepRun {
    /// Rows `rows` of `step`, one of the step's row arrays (its positions, its tokens): past its
    /// end a slice-index panic, the same as any read of them past it.
    pub fn within<T>(step: &[T], rows: std::ops::Range<usize>) -> Self {
        let run = &step[rows.clone()];
        Self {
            start: rows.start as u32,
            len: run.len() as u32,
        }
    }
}

/// Its rows.
impl From<StepRun> for std::ops::Range<usize> {
    fn from(run: StepRun) -> Self {
        run.start as usize..(run.start + run.len) as usize
    }
}

/// ⭐ THE ONE RAGGED TABLE: every row's elements end to end in one store, and where each row ends
/// in another, their room grown by the rows that need it and kept after. A row is appended whole
/// and read as a slice, and a table refilled every step keeps its room, so it grows only past the
/// most any step before it held.
#[derive(Clone)]
pub struct RaggedRows<T: Copy> {
    elements: Vec<T>,
    ends: Vec<usize>,
}

impl<T: Copy> Default for RaggedRows<T> {
    /// An empty table, its room grown by the rows it is given.
    fn default() -> Self {
        Self {
            elements: Vec::new(),
            ends: Vec::new(),
        }
    }
}

impl<T: Copy> RaggedRows<T> {
    /// Appends a row holding `values`, in order.
    pub fn push_row(&mut self, values: impl IntoIterator<Item = T>) {
        self.elements.extend(values);
        self.ends.push(self.elements.len());
    }

    /// Removes every row. The room stays.
    pub fn clear(&mut self) {
        self.elements.clear();
        self.ends.clear();
    }

    /// Whether it holds no row.
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// Its rows, in order: how many is the iterator's own length.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &[T]> + '_ {
        (0..self.ends.len()).map(|i| &self[i])
    }
}

/// Row `i`: past the rows it holds, a slice-index panic.
impl<T: Copy> std::ops::Index<usize> for RaggedRows<T> {
    type Output = [T];

    fn index(&self, i: usize) -> &[T] {
        let start = i.checked_sub(1).map_or(0, |p| self.ends[p]);
        &self.elements[start..self.ends[i]]
    }
}

impl<T: Copy + fmt::Debug> fmt::Debug for RaggedRows<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// Tables are equal when they hold the same rows, whatever their room.
impl<T: Copy + PartialEq> PartialEq for RaggedRows<T> {
    fn eq(&self, other: &Self) -> bool {
        *self.ends == *other.ends && *self.elements == *other.elements
    }
}

impl<T: Copy + Eq> Eq for RaggedRows<T> {}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table appends whole rows and reads them back, and keeps its room when emptied.
    #[test]
    fn a_table_appends_whole_rows_and_reads_them_back() {
        let mut t = RaggedRows::<u32>::default();
        t.push_row([1, 2]);
        t.push_row([]);
        t.push_row([3, 4]);
        assert_eq!(t.iter().len(), 3);
        assert_eq!(
            t.iter().collect::<Vec<_>>(),
            vec![&[1, 2][..], &[], &[3, 4]]
        );
        assert_eq!(t.iter().nth(3), None);
        let room = t.elements.capacity();
        t.clear();
        assert!(t.is_empty());
        assert_eq!(t.elements.capacity(), room);
        t.push_row([9]);
        assert_eq!(&t[0], &[9]);
    }

    #[test]
    fn a_list_writes_within_its_room_and_keeps_it() {
        let mut list = Bounded::<u32>::new(Bound::new(4));
        list.push(1);
        list.extend_from_slice(&[2, 3, 4]);
        assert_eq!(list, vec![1, 2, 3, 4]);
        list.retain(|&v| v % 2 == 0);
        assert_eq!(list, vec![2, 4]);
        list.truncate(1);
        assert_eq!(list, vec![2]);
        list.refill(std::iter::repeat_n(9, 3));
        assert_eq!(list, vec![9, 9, 9]);
        list.refill(std::iter::repeat_n(0, 1));
        assert_eq!(list, vec![0]);
        list.clear();
        assert!(list.is_empty());
        assert_eq!(list.bound(), Bound::new(4));
        assert_eq!(list.clone().bound(), Bound::new(4));
    }

    /// A list written over holds exactly what it is given, grown, shrunk, replaced or the same.
    #[test]
    fn a_list_written_over_holds_what_it_is_given() {
        let mut list = Bounded::<u32>::new(Bound::new(4));
        for values in [
            &[1, 2][..],
            &[1, 2],
            &[1, 2, 3],
            &[1, 5],
            &[7, 8, 9, 10],
            &[],
        ] {
            list.write_over(values);
            assert_eq!(list, values.to_vec());
        }
        assert_eq!(list.bound(), Bound::new(4));
    }

    /// A list of a type with no default holds only what it was given, even after it shrinks past
    /// written slots.
    #[test]
    fn a_list_reads_only_what_it_holds() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Page(u32);
        let mut list = Bounded::new(Bound::new(3));
        assert!(list.is_empty());
        list.extend_from_slice(&[Page(7), Page(8)]);
        assert_eq!(list, vec![Page(7), Page(8)]);
        list.truncate(1);
        assert_eq!(list, vec![Page(7)]);
        let clone = list.clone();
        assert_eq!(
            (clone.bound(), clone.as_slice()),
            (Bound::new(3), &[Page(7)][..])
        );
    }

    #[test]
    #[should_panic]
    fn a_refill_past_the_bound_is_a_slice_index_panic() {
        let mut list = Bounded::<u32>::new(Bound::new(2));
        list.refill(std::iter::repeat_n(0, 3));
    }

    #[test]
    #[should_panic]
    fn a_write_past_the_bound_is_a_slice_index_panic() {
        let mut list = Bounded::<u32>::new(Bound::new(1));
        list.push(1);
        list.push(2);
    }
}
