# ⭐ THE CARD-HOST ENV, SOURCED — never run directly. The Spyre library path and
# the deeptools share path every card-side script needs, stated ONCE (the law:
# a path list spelled twice is a defect waiting to diverge). Sourced by
# backends/spyre-hw/build.sh, scripts/spyre-hw-card-gate.sh,
# scripts/spyre_card_timing.sh, scripts/spyre_pr_cells.sh and
# scripts/bench_spyre_startup.sh.
#
# The PREPEND form, deliberately: whatever the shell already holds stays, after
# the Spyre directories. A conda/CUDA/MKL LD_LIBRARY_PATH must never mask the
# deeptools loader path — the bake opens the dxp store by loader identity, and
# a bake without it opens it under a different identity and WIPES it.
export LD_LIBRARY_PATH="/opt/ibm/spyre/senlib/lib:/opt/ibm/spyre/runtime/lib:/opt/ibm/spyre/deeptools/lib:/opt/ibm/spyre/spyre-comms/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DEEPTOOLS_PATH="/opt/ibm/spyre/deeptools/share"
