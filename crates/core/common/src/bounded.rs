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

    /// Holds `len` elements: the first `len` it holds, then `value` up to `len`.
    pub fn resize(&mut self, len: usize, value: T) {
        // As `extend_from_slice`: the slots it grows into come from the room not yet written.
        let grows = len.saturating_sub(self.slots.len());
        let _ = &self.slots.spare_capacity_mut()[..grows];
        self.slots.resize(len, value);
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

/// A store a [`RaggedRows`] keeps its elements and its row ends in: appended to, emptied, read as
/// the slice of what it holds.
pub trait RowStore<T>: Deref<Target = [T]> {
    /// Appends `value`.
    fn push(&mut self, value: T);
    /// Removes every element. The room stays.
    fn clear(&mut self);
}

impl<T> RowStore<T> for Vec<T> {
    fn push(&mut self, value: T) {
        Vec::push(self, value);
    }

    fn clear(&mut self) {
        Vec::clear(self);
    }
}

impl<T: Copy> RowStore<T> for Bounded<T> {
    fn push(&mut self, value: T) {
        Bounded::push(self, value);
    }

    fn clear(&mut self) {
        Bounded::clear(self);
    }
}

/// How a [`RaggedRows`]'s stores get their room: [`Taken`] once, or [`Grown`] by the steps that
/// fill them.
pub trait Room {
    type Store<T: Copy>: RowStore<T>;
}

/// Room taken once, when the table is made ([`Bounded`]): a write past it is a slice-index panic.
pub enum Taken {}

impl Room for Taken {
    type Store<T: Copy> = Bounded<T>;
}

/// Room grown by the writes that need it and kept after ([`Vec`]): a table refilled in place grows
/// only past the most any step before it held.
pub enum Grown {}

impl Room for Grown {
    type Store<T: Copy> = Vec<T>;
}

/// ⭐ THE ONE RAGGED TABLE: every row's elements end to end in one store, and where each row ends
/// in another, both of `R`'s room ([`Taken`] by default, or [`Grown`]). A row is appended whole and
/// read as a slice, and a table refilled every step keeps its room, so it allocates nothing while
/// its rows fit the room it holds.
pub struct RaggedRows<T: Copy, R: Room = Taken> {
    elements: R::Store<T>,
    ends: R::Store<usize>,
}

impl<T: Copy> RaggedRows<T, Taken> {
    /// An empty table with room for `rows` rows of `elements` elements between them.
    pub fn new(rows: Bound, elements: Bound) -> Self {
        Self {
            elements: Bounded::new(elements),
            ends: Bounded::new(rows),
        }
    }
}

impl<T: Copy> Default for RaggedRows<T, Grown> {
    /// An empty table, its room grown by the rows it is given.
    fn default() -> Self {
        Self {
            elements: Vec::new(),
            ends: Vec::new(),
        }
    }
}

impl<T: Copy, R: Room> RaggedRows<T, R> {
    /// Appends a row holding `values`, in order.
    pub fn push_row(&mut self, values: impl IntoIterator<Item = T>) {
        for v in values {
            self.elements.push(v);
        }
        self.ends.push(self.elements.len());
    }

    /// Removes every row. The room stays.
    pub fn clear(&mut self) {
        self.elements.clear();
        self.ends.clear();
    }

    /// How many rows it holds.
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// Whether it holds no row.
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// Row `i`, if it holds one.
    pub fn get(&self, i: usize) -> Option<&[T]> {
        let end = *self.ends.get(i)?;
        let start = i.checked_sub(1).map_or(0, |p| self.ends[p]);
        Some(&self.elements[start..end])
    }

    /// Its rows, in order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &[T]> + '_ {
        (0..self.len()).map(|i| &self[i])
    }
}

impl<T: Copy, R: Room> std::ops::Index<usize> for RaggedRows<T, R> {
    type Output = [T];

    fn index(&self, i: usize) -> &[T] {
        self.get(i).expect("a row the table holds")
    }
}

/// A clone has the same room as the original.
impl<T: Copy, R: Room> Clone for RaggedRows<T, R>
where
    R::Store<T>: Clone,
    R::Store<usize>: Clone,
{
    fn clone(&self) -> Self {
        Self {
            elements: self.elements.clone(),
            ends: self.ends.clone(),
        }
    }
}

impl<T: Copy + fmt::Debug, R: Room> fmt::Debug for RaggedRows<T, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// Tables are equal when they hold the same rows, whatever their room.
impl<T: Copy + PartialEq, R: Room> PartialEq for RaggedRows<T, R> {
    fn eq(&self, other: &Self) -> bool {
        *self.ends == *other.ends && *self.elements == *other.elements
    }
}

impl<T: Copy + Eq, R: Room> Eq for RaggedRows<T, R> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_appends_whole_rows_and_reads_them_back() {
        let mut t = RaggedRows::<u32>::new(Bound::new(3), Bound::new(5));
        t.push_row([1, 2]);
        t.push_row([]);
        t.push_row([3, 4]);
        assert_eq!(t.len(), 3);
        assert_eq!(t.iter().collect::<Vec<_>>(), vec![&[1, 2][..], &[], &[3, 4]]);
        assert_eq!(t.get(3), None);
        t.clear();
        assert!(t.is_empty());
        t.push_row([9]);
        assert_eq!(&t[0], &[9]);
    }

    /// A grown table reads as a taken one holding the same rows, and keeps its room when emptied.
    #[test]
    fn a_grown_table_is_the_same_table() {
        let mut grown = RaggedRows::<u32, Grown>::default();
        grown.push_row([1, 2]);
        grown.push_row([]);
        let mut taken = RaggedRows::<u32>::new(Bound::new(2), Bound::new(2));
        taken.push_row([1, 2]);
        taken.push_row([]);
        assert_eq!(grown.iter().collect::<Vec<_>>(), taken.iter().collect::<Vec<_>>());
        let room = grown.elements.capacity();
        grown.clear();
        assert!(grown.is_empty());
        assert_eq!(grown.elements.capacity(), room);
    }

    #[test]
    #[should_panic]
    fn a_table_never_grows_past_its_room() {
        let mut t = RaggedRows::<u32>::new(Bound::new(1), Bound::new(4));
        t.push_row([1]);
        t.push_row([2]);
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
        list.resize(3, 9);
        assert_eq!(list, vec![2, 9, 9]);
        list.resize(1, 0);
        assert_eq!(list, vec![2]);
        list.clear();
        assert!(list.is_empty());
        assert_eq!(list.bound(), Bound::new(4));
        assert_eq!(list.clone().bound(), Bound::new(4));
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
    fn a_resize_past_the_bound_is_a_slice_index_panic() {
        let mut list = Bounded::<u32>::new(Bound::new(2));
        list.resize(3, 0);
    }

    #[test]
    #[should_panic]
    fn a_write_past_the_bound_is_a_slice_index_panic() {
        let mut list = Bounded::<u32>::new(Bound::new(1));
        list.push(1);
        list.push(2);
    }
}
