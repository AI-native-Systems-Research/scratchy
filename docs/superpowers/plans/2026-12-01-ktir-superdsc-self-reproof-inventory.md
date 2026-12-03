# ktir-superdsc self-re-proof inventory — whole_function.rs

Date: 2026-12-01. File: `backends/spyre/crates/ktir/ktir-superdsc/src/emit/whole_function.rs`
(14,228 lines; 215 `err(` sites total, ~175 in production code — the rest are `cfg(test)`).
Base: upstream main `9c2fcd0b29` + this branch's comment cuts (line numbers are current to this
branch).

A **self-re-proof** is a bake-time refusal that re-checks a fact the surrounding walk state,
types, or an earlier mint already carries — a second statement of a law, in refusal form. Most
of the ~175 `err()` sites are NOT in this inventory: they refuse facts of the INPUT program
(unreadable attrs, unshaped results, unrecognized forms) and are load-bearing. Converting
anything below to a type constraint is the AUDITOR's design call; the "candidate constraint"
column is a sketch of the shape, not a proposal.

Counts vs the campaign map: the map said "9× `layout: None` test arms" — 8 remain
(the 9th may have been the pass-through arm at :4695, which returns rather than refuses). The
map's "inter map re-walked 8×" is 9 `region_for_operand` call sites inside the walk plus 4
`regions(k)` re-walk sites, listed in full below.

## Cluster 1 — the walk's `inter` map vs the `region_for_operand` re-walk

The walk mints a `Region` per intermediate into `inter` (one statement), then per-operand call
sites re-derive "where does this value live" by re-walking the IR (`region_for_operand` → load →
tile → view → parameter, then `regions(k)` — itself a fresh re-walk per call). The re-walk is
consulted FIRST and the walk's own map second (`.or_else(|| inter.get(..))`) — inverted
authority — and the miss of the union is its own refusal family.

| Line | Claim it re-derives | ONE authoritative statement | Candidate constraint (auditor's call) |
|---|---|---|---|
| 5146 | source region of a re-framed value | `inter`, minted when the producer lowered | operand type that is a parameter-window OR a minted inter — no runtime union |
| 5211 | stick-permute's source region | same | same |
| 5317 | stick-permute's source region (second arm) | same | same |
| 5899 | reshape's source region | same | same |
| 5966 | head-major transpose's source region | same | same |
| 6237 | leading-axis reduction's source region | same | same |
| 6834 | any op input: parameter / inter / splat triple fallback | same + the splat walk | same |
| 7336 | fp8 dot's ws scale row | same | same |
| 7906 | every load's region, for the scatter-destination check | same — and this site swallows the re-walk's `Error` with `.ok()` | same; the `.ok()` swallow is separately flagged (catch-and-continue on a walk error) |
| 3775, 4226, 7028, 7941 | `regions(k)` — the parameter walk, re-run per call | the parameter walk's one statement (`lower_ktir_to_superdsc.rs:1649`) | compute once per function, thread it (the `Defs` index at :8220 is the precedent) |
| 7114 | `inter` contains the region of the copy the walk just emitted | the emit and the insert are one transaction | a mint fn that returns the region it inserted |
| 10214 | the gather tile's defining op, re-`find`-ed after `gathers_of` recorded it | `gathers_of`'s `Gather` already saw the op | carry `&Operation` in `Gather` |
| 9792 | same re-`find` in `land_page`'s gather framing | same | same |
| 5902, 5968, 6239, 6876 | "holds no buffer for" — the union-miss refusals | — | disappears with the operand union type above |

## Cluster 2 — store/window agreement after the walk minted the region

| Line | Claim it re-derives | ONE authoritative statement | Candidate constraint (auditor's call) |
|---|---|---|---|
| 8034 | a stored value's region == the store's window, whole | the walk minted BOTH (the held region and the store's tile) | store arm typed to take the held `Region` |
| 5364 | the stick-major landing window is those bytes whole | the walk's minted held region | same |
| 3978, 3990 | the row-fold recognizer re-walks the store→tile→view chain; the message itself admits "The store's own op refuses the same chain when the walk reaches it" | the walk's store arm | one shared store-chain reader both consume |
| 4135, 4150 | the family's row windows tile the view exactly | the members' own stated windows | a partition type built at recognition |

## Cluster 3 — sweep/band/tiling re-checks

| Line | Claim it re-derives | ONE authoritative statement | Candidate constraint (auditor's call) |
|---|---|---|---|
| 3703 | swept operands state one window over one view | the mint's sweep | sweep-carrying operand list type |
| 3717 | the result type's rows == the operands' sweep | the result type | same |
| 3738 | one band across an op's inputs | bands are minted only by `windowed_region`'s uniform arm | band-carrying operand type |
| 5921 | a re-frame's column/dense world agrees with the source region | the frame pass's `world` + the region mint | frame-aware region type |
| 6937 | a broadcast operand is degenerate on its sprayed axis | the program's broadcast statement vs the region's extent | broadcast-aware operand type (note: the Y axis deliberately has NO third check — :6925 records "a third here would be a copy that can drift"; Col/Mb still do) |
| 6271 | a leading-axis reduction folds whole equal row blocks | the source region + the result type | a division type that refuses non-exact |

## Cluster 4 — probe-vs-real mint divergence

| Line | Claim it re-derives | ONE authoritative statement | Candidate constraint (auditor's call) |
|---|---|---|---|
| 4721 | the scratchpad-plan probe lowering minted the same tensor set as the real lowering | there is ONE lowering; the probe is a full second run of `lower_function_folded` | a probe that shares the mint (or a plan derived from the single pass) |

## Cluster 5 — orientation agreement

| Line | Claim it re-derives | ONE authoritative statement | Candidate constraint (auditor's call) |
|---|---|---|---|
| 10067 | `b_orient` is `Some` — minted `Some` iff `Program::Matmul` at :6629 | the correspondence is stated by the minting `if` itself | `b_orient: BOrient` carried inside a Matmul-only variant (the `Option` exists only because the type widens it) |
| 7177 | `from_parameter[1]` exists — the comment itself says "n_in is 2 for a matmul so operand 1 always exists" | the matmul's own arity | an operand-pair type |

## Cluster 6 — geometry re-checks (frame vs typed geometry)

| Line | Claim it re-derives | ONE authoritative statement | Candidate constraint (auditor's call) |
|---|---|---|---|
| 1345 | `HeadMajorCopies`' two regions' frames == the typed geometry handed to the same constructor | the typed `HeadGeometry` | regions minted FROM the geometry (the ctor is the only writer) |
| 6107 | the head-major source's rows == `heads · rows` | the pair's typed geometry | same |
| 7645 | the activation's rows == `heads · rows` | same | same |
| 7632 | `head_geom` is `Some` under the query-row-major plan | walk state set at :5165/:5622 | a plan-carrying type (the `Option` is walk-phase, not program fact) |

## Cluster 7 — `layout: None` unit-test arms (8 sites)

Every site refuses the same thing: the caller passed `Option<&BundleLayout>` as `None`, which
only in-tree unit tests do — the door and the plan path always pass `Some` (the pass-through at
:4695 is the ninth arm; it returns rather than refuses).

| Line | Refusal | Candidate constraint (auditor's call) |
|---|---|---|
| 4896 | a walk's carried state needs a layout | `&BundleLayout` non-optional in the walk's type; a separate `cfg(test)` entry point supplies the test arm |
| 5206 | a stick permute needs a layout | same |
| 5312 | a stick permute needs a layout (second arm) | same |
| 5434 | a page gather needs a layout | same |
| 6232 | a leading-axis reduction needs a layout | same |
| 7488 | an intermediate result needs a layout | same |
| 9009 | a splatted dense operand needs a layout | same |
| 10244 | a gathered matmul's B needs a layout | same |

## Borderline (recorded for the auditor to prune)

| Line | Claim | Note |
|---|---|---|
| 7497 | a yielded value's dims == its carried buffer's dims | both are walk state (yield_target + result type) |
| 7507 | no read of a carried value after the op writing its next value | input-program fact, but checked by a `last_read` re-walk |
| 7970 | every indirect tile the program states was consumed by a lowered op | the walk's own `gather_carried` completeness; the doc (:7965) records why the join cannot know it — a consumption-typed join is the constraint shape |
| 8148, 8158 | `world_of`: the value is sprayed / was never indexed by the solve | the solve's own index completeness; a total map or world-carrying value type |
| 10232 | a gathered value has exactly one consumer | input fact (the fold-destroys-interior law), re-walked to count |
| 7913 | a scatter's destination is never also read | input fact; its input set is built by the error-swallowing re-walk at :7906 |

## The three most load-bearing candidates

1. **:4721 (cluster 4)** — the probe is an entire second run of the lowering; a probe that
   shares the mint deletes the re-run AND the equality refusal, the largest single duplication
   of computation in the file.
2. **Cluster 1 as a whole** — one operand type ("a parameter window or a minted inter") deletes
   ~14 refusal/re-derivation sites and inverts the `.or_else` authority back to the walk's own
   record; `regions(k)`'s four re-walk sites go with it.
3. **Cluster 7** — one signature change (`&BundleLayout` not `Option<...>`) deletes all 8
   refusals at once; the test arm becomes a separate entry point the tests name explicitly.
