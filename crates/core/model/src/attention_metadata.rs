// SPDX-License-Identifier: Apache-2.0
//! Attention metadata for cross-request batched forward passes.
//!
//! `AttentionMetadata` describes how tokens from multiple requests are
//! packed into a single flat `[total_tokens, ...]` tensor. The per-request
//! slicing information lets attention layers split Q/K/V back to per-request
//! tensors while all other ops (embedding, projections, norms, MLP, lm_head)
//! run on the full batched tensor.

use scratchy_core_common::{Bounded, RaggedRows, RequestId};

/// One request of a batch, as [`AttentionMetadata::push`] lays it.
#[derive(Clone, Debug)]
pub struct BatchedRequest<'a> {
    pub req_id: RequestId,
    /// The positions of its tokens this step: those before `start` are already in the block pool,
    /// and it runs `len()` of them.
    pub tokens: std::ops::Range<usize>,
    pub is_prefill: bool,
    /// Its full group's blocks.
    pub blocks: &'a [usize],
}

/// Metadata describing a batch of requests packed into flat tensors.
///
/// All token IDs and positions are concatenated in request order:
/// `[req_0_tokens..., req_1_tokens..., ...]`. The `query_start_loc` offsets
/// let attention layers narrow to per-request slices.
///
/// A batch keeps one and relays it each step ([`Self::clear`], [`Self::push`]): every column is
/// refilled in the room the steps before it grew.
#[derive(Debug, Clone)]
pub struct AttentionMetadata {
    /// Number of requests in this batch.
    pub num_reqs: usize,
    /// Total number of tokens across all requests.
    pub total_tokens: usize,
    /// Cumulative token offsets, length `num_reqs + 1`.
    /// `query_start_loc[i]` is the start of request `i`'s tokens in the flat tensor.
    /// `query_start_loc[num_reqs]` == `total_tokens`.
    pub query_start_loc: Vec<usize>,
    /// Tokens scheduled for each request (prefill: prompt len, decode: 1).
    pub q_lens: Vec<usize>,
    /// Total context length per request (cached + new tokens).
    pub seq_lens: Vec<usize>,
    /// Per-request paged block IDs for the FULL/global KV-cache group (group 0), a row each,
    /// refilled each step in the room the steps before it grew.
    pub block_ids: RaggedRows<usize>,
    /// Per-SLIDING-GROUP, per-request paged block IDs (vLLM group-shared
    /// layout): `sliding_groups[s][req][logical]`. gemma4 has N sliding groups
    /// (group `s` here = KV-cache group `s + 1`); group 0 = full uses
    /// [`Self::block_ids`]. Empty on non-SWA models (every layer → group 0).
    pub sliding_groups: Vec<RaggedRows<usize>>,
    /// Tokens already in block pool per request.
    pub tokens_before: Vec<usize>,
    /// Whether each request is prefill vs decode.
    pub is_prefill: Vec<bool>,
    /// Request IDs in batch order.
    pub req_ids: Vec<RequestId>,
}

impl Default for AttentionMetadata {
    fn default() -> Self {
        Self {
            num_reqs: 0,
            total_tokens: 0,
            query_start_loc: vec![0],
            q_lens: Vec::new(),
            seq_lens: Vec::new(),
            block_ids: RaggedRows::default(),
            sliding_groups: Vec::new(),
            tokens_before: Vec::new(),
            is_prefill: Vec::new(),
            req_ids: Vec::new(),
        }
    }
}

impl AttentionMetadata {
    /// No request yet, with a table for each of `sliding_groups` — the sliding groups of the
    /// request that has the most — each empty: every column named, so a column added fails this
    /// build until its refill is stated. The room stays.
    pub fn clear(&mut self, sliding_groups: &[Bounded<usize>]) {
        let Self {
            num_reqs,
            total_tokens,
            query_start_loc,
            q_lens,
            seq_lens,
            block_ids,
            sliding_groups: sliding,
            tokens_before,
            is_prefill,
            req_ids,
        } = self;
        *num_reqs = 0;
        *total_tokens = 0;
        query_start_loc.clear();
        query_start_loc.push(0);
        q_lens.clear();
        seq_lens.clear();
        block_ids.clear();
        sliding.resize_with(sliding_groups.len(), RaggedRows::default);
        sliding.iter_mut().for_each(RaggedRows::clear);
        tokens_before.clear();
        is_prefill.clear();
        req_ids.clear();
    }

    /// Appends `r`, its tokens after the batch's so far. Its sliding groups' rows are the caller's
    /// to append, a row each group.
    pub fn push(&mut self, r: BatchedRequest<'_>) {
        let q_len = r.tokens.len();
        self.num_reqs += 1;
        self.total_tokens += q_len;
        self.query_start_loc.push(self.total_tokens);
        self.q_lens.push(q_len);
        self.seq_lens.push(r.tokens.end);
        self.block_ids.push_row(r.blocks.iter().copied());
        self.tokens_before.push(r.tokens.start);
        self.is_prefill.push(r.is_prefill);
        self.req_ids.push(r.req_id);
    }

    /// Returns `(start_offset, q_len)` for request `req_idx` in the flat tensor.
    pub fn request_slice(&self, req_idx: usize) -> (usize, usize) {
        let start = self.query_start_loc[req_idx];
        let q_len = self.q_lens[req_idx];
        (start, q_len)
    }

    /// True if every request in the batch is a decode (q_len == 1).
    pub fn is_all_decode(&self) -> bool {
        self.is_prefill.iter().all(|&p| !p)
    }

    /// Indices of the last token per request in the flat `[total_tokens]` tensor.
    ///
    /// For decode requests (q_len=1) this is the token itself. For prefill
    /// requests this is the last prompt token. Used to gather hidden states
    /// before the LM head so we only compute `[num_reqs, vocab]` logits
    /// instead of `[total_tokens, vocab]`.
    pub fn sample_indices(&self) -> Vec<u32> {
        self.query_start_loc[..self.num_reqs]
            .iter()
            .zip(&self.q_lens)
            .map(|(&start, &qlen)| (start + qlen - 1) as u32)
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// A batch of `requests`: `(tokens_before, q_len, is_prefill, blocks)` each.
    fn batch(requests: &[(usize, usize, bool, &[usize])]) -> AttentionMetadata {
        let mut meta = AttentionMetadata::default();
        meta.clear(&[]);
        for &(tokens_before, q_len, is_prefill, blocks) in requests {
            meta.push(BatchedRequest {
                req_id: RequestId::mint(),
                tokens: tokens_before..tokens_before + q_len,
                is_prefill,
                blocks,
            });
        }
        meta
    }

    fn sample_metadata() -> AttentionMetadata {
        // Batch: req0 is prefill with 5 tokens, req1 is decode with 1 token.
        batch(&[(0, 5, true, &[0, 1]), (9, 1, false, &[2, 3])])
    }

    /// A batch relaid in place is the batch laid fresh.
    #[test]
    fn a_relaid_batch_is_a_fresh_one() {
        let mut meta = sample_metadata();
        meta.clear(&[]);
        meta.push(BatchedRequest {
            req_id: RequestId::mint(),
            tokens: 3..5,
            is_prefill: false,
            blocks: &[7],
        });
        let fresh = batch(&[(3, 2, false, &[7])]);
        assert_eq!(
            (
                meta.num_reqs,
                meta.total_tokens,
                &meta.query_start_loc,
                &meta.q_lens
            ),
            (
                fresh.num_reqs,
                fresh.total_tokens,
                &fresh.query_start_loc,
                &fresh.q_lens
            )
        );
        assert_eq!(
            (&meta.seq_lens, &meta.block_ids),
            (&fresh.seq_lens, &fresh.block_ids)
        );
        assert_eq!(
            (&meta.tokens_before, &meta.is_prefill),
            (&fresh.tokens_before, &fresh.is_prefill)
        );
        assert_eq!(&meta.block_ids[0], &[7]);
        assert_eq!(meta.seq_lens, [5]);
    }

    #[test]
    fn test_request_slice() {
        let meta = sample_metadata();
        assert_eq!(meta.request_slice(0), (0, 5));
        assert_eq!(meta.request_slice(1), (5, 1));
    }

    #[test]
    fn test_is_all_decode() {
        let meta = sample_metadata();
        assert!(!meta.is_all_decode());

        let all_decode = batch(&[(9, 1, false, &[0]), (19, 1, false, &[1])]);
        assert!(all_decode.is_all_decode());
    }

    #[test]
    fn test_query_start_loc_consistency() {
        let meta = sample_metadata();
        assert_eq!(meta.query_start_loc.len(), meta.num_reqs + 1);
        assert_eq!(*meta.query_start_loc.last().unwrap(), meta.total_tokens);
        for i in 0..meta.num_reqs {
            assert_eq!(
                meta.query_start_loc[i + 1] - meta.query_start_loc[i],
                meta.q_lens[i]
            );
        }
    }
}
