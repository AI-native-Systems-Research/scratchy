// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project

//! ⭐ TEXT IN BUFFERS AN ENGINE LENDS. A [`DeltaText`] holds its text in a buffer its engine's
//! [`TextLender`] lent it, and gives the buffer back, emptied, when dropped: a buffer is made only
//! while every one lent is still held, and grows only past the longest text it has held.

use std::sync::Arc;

use scratchy_core_common::Bound;

/// ⭐ A TEXT, IN A BUFFER ITS ENGINE LENDS ([`TextLender`]): a step's delta, or a request's whole
/// detokenized output. Dropped, by whichever holder wrote it out, the buffer goes back to the
/// engine for a later text, so a steady stream's text allocates nothing. It reads as the `str` it
/// holds.
pub struct DeltaText {
    text: String,
    lender: Arc<TextLender>,
}

impl DeltaText {
    /// Appends `text`.
    pub fn push_str(&mut self, text: &str) {
        self.text.push_str(text);
    }

    /// Takes room for `room` bytes in all, once: a buffer that held a longer text has it already.
    pub fn reserve(&mut self, room: Bound) {
        self.text
            .reserve(room.get().saturating_sub(self.text.len()));
    }

    /// Keeps the first `len` bytes, a character boundary.
    pub fn truncate(&mut self, len: usize) {
        self.text.truncate(len);
    }

    /// Appends `c`.
    pub fn push(&mut self, c: char) {
        self.text.push(c);
    }

    /// The text, to append to in place: a decode that writes a `String` writes it here.
    pub(crate) fn as_mut_string(&mut self) -> &mut String {
        &mut self.text
    }
}

impl std::fmt::Write for DeltaText {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        self.push_str(text);
        Ok(())
    }
}

/// An engine's idle text buffers, which its [`DeltaText`]s go back to when dropped: as many as
/// the engine ever had held at once, each as long as the longest text it held.
#[derive(Debug, Default)]
pub struct TextLender {
    idle: std::sync::Mutex<Vec<String>>,
}

impl TextLender {
    /// `text`, in one of this engine's idle buffers: a new one only while every buffer it lent
    /// is still held, and grown only past the longest text that buffer held.
    pub fn lend(self: &Arc<Self>, text: &str) -> DeltaText {
        let mut lent = self.idle().pop().unwrap_or_default();
        lent.push_str(text);
        DeltaText {
            text: lent,
            lender: Arc::clone(self),
        }
    }

    /// The idle buffers. A poisoned lock hands back its list: a buffer is plain bytes, and a
    /// panicked holder left no text half-made in one (each is emptied before it goes back).
    fn idle(&self) -> std::sync::MutexGuard<'_, Vec<String>> {
        self.idle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl Drop for DeltaText {
    fn drop(&mut self) {
        let mut text = std::mem::take(&mut self.text);
        text.clear();
        self.lender.idle().push(text);
    }
}

impl std::ops::Deref for DeltaText {
    type Target = str;

    fn deref(&self) -> &str {
        &self.text
    }
}

impl Clone for DeltaText {
    fn clone(&self) -> Self {
        self.lender.lend(&self.text)
    }
}

impl PartialEq for DeltaText {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl Eq for DeltaText {}

impl std::fmt::Debug for DeltaText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&**self, f)
    }
}

impl serde::Serialize for DeltaText {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self)
    }
}
