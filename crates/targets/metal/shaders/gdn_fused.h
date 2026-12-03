// SPDX-License-Identifier: Apache-2.0
//
// The geometry the one-command Gated-DeltaNet kernels share (`gdn_decode`, `gdn_verify`): their
// baked constants 0-6 — the scan's (num_k_heads, num_v_heads, head_k, head_v, scale), the conv
// kernel width, the norm's eps — and what follows from them. It declares constants, so it has no
// guard: the bake re-reads it in every kernel's compile (`baked.h`), after the shader's `baked.h`.

SCRATCHY_CONSTANT(uint, GDN_FUSED_NUM_K_HEADS, 0);
SCRATCHY_CONSTANT(uint, GDN_FUSED_NUM_V_HEADS, 1);
SCRATCHY_CONSTANT(uint, GDN_FUSED_HEAD_K, 2);
SCRATCHY_CONSTANT(uint, GDN_FUSED_HEAD_V, 3);
SCRATCHY_CONSTANT(float, GDN_FUSED_SCALE, 4);
SCRATCHY_CONSTANT(uint, GDN_FUSED_CONV_KERNEL, 5);
SCRATCHY_CONSTANT(float, GDN_FUSED_EPS, 6);

constant constexpr uint H = GDN_FUSED_NUM_K_HEADS;
constant constexpr uint HV = GDN_FUSED_NUM_V_HEADS;
constant constexpr uint K = GDN_FUSED_HEAD_K;
constant constexpr uint Vd = GDN_FUSED_HEAD_V;
// Value heads a key head serves.
constant constexpr uint R = HV / H;
constant constexpr uint KEY_DIM = H * K;
constant constexpr uint VALUE_DIM = HV * Vd;
constant constexpr uint CONV_DIM = 2u * KEY_DIM + VALUE_DIM;
constant constexpr uint THREADS = 1024u;
constant constexpr uint SIMDGROUPS = THREADS / 32u;
constant constexpr uint NPT = K / 32u;
constant constexpr uint STATE_LEN = GDN_FUSED_CONV_KERNEL - 1u;
// A slot's ssm elements, as the scan lays them out.
constant constexpr uint SSM_SLOT_LEN = HV * Vd * K;
// The state rows a simdgroup holds at once.
constant constexpr uint BATCH = 4u;

static_assert(K % 32u == 0u && K / 32u > 0u, "lanes split head_k");
static_assert(HV % H == 0u, "a key head serves whole value heads");
static_assert(STATE_LEN < 8u, "the conv window lives in registers");
