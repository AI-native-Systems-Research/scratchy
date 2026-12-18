# umT5's encoder, the text encoder Wan2.1 conditions on, in the target language: token ids to
# hidden rows. The structure is transformers' `UMT5EncoderModel`, checked against it by
# `test_umt5_parity.py`. A weight is addressed exactly as the checkpoint's module tree names it
# (`encoder.block[l].layer[0].SelfAttention.q`); the bound names come from `umt5.json`.
#
# umT5 differs from T5 in one place: every layer learns its own relative-position bias (T5 reuses
# layer 0's). Which bucket a (query, key) pair reads depends only on constants, so the bucket
# table is one constant for the whole model.
#
# By binding time (#1754 mechanism E):
#   Const    BUCKETS
#   Load     each layer's position bias: a weight gathered at a constant index (24 layers of
#            [64, 512, 512] at umT5-XXL's size, so the compiler may as well gather it in the
#            attention's score loop as store it)
#   Request  the padding bias and every row
from prelude import *

BUCKETS = relative_buckets(text_len, num_buckets, max_distance)


def position_bias(table):
    """[num_heads, text_len, text_len]: each head's learned bias at each (query, key) pair's bucket."""
    return permute(reshape(gather(table, BUCKETS), [text_len, text_len, -1]), [2, 0, 1])


def self_attn(x, bias, a):
    q = gemm(x, a.q) * d_kv**0.5  # T5's scores are unscaled; `attention` divides by sqrt(head_dim)
    return gemm(attention(q, gemm(x, a.k), gemm(x, a.v), num_heads, mask=bidirectional, bias=bias), a.o)


def gated_gelu(x, f):
    return gemm(gelu_tanh(gemm(x, f.wi_0)) * gemm(x, f.wi_1), f.wo)


@forward
def umt5(ids: Tensor[text_len], valid: Tensor[text_len]) -> Tensor[text_len, d_model]:
    """`valid` is the tokenizer's attention mask: 1 on a token, 0 on padding."""
    padding = log(valid)  # a key's score bias: 0 on a token, -inf on padding
    h = gather(shared, ids)
    for l in range(num_layers):
        s, f = encoder.block[l].layer[0], encoder.block[l].layer[1]
        a = s.SelfAttention
        h = h + self_attn(rmsnorm(h, s.layer_norm, eps), position_bias(a.relative_attention_bias) + padding, a)
        h = h + gated_gelu(rmsnorm(h, f.layer_norm, eps), f.DenseReluDense)
    return rmsnorm(h, encoder.final_layer_norm, eps)
