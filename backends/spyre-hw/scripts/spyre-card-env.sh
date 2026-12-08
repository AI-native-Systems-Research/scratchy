# ⭐ THE CARD-HOST ENV, SOURCED — never run directly. The Spyre library path and
# the deeptools share path, stated ONCE (the law: a path list spelled twice is
# a defect waiting to diverge). Sourced by backends/spyre-hw/scripts/spyre-hw-card-gate.sh, and
# by hand before running what a card build made — the places the
# loader-identity law below bites. The measurement scripts
# (spyre_card_timing.sh, spyre_pr_cells.sh, bench_spyre_startup.sh) keep their
# own historical forms deliberately: they run binaries, not bakes, and a bench
# that silently changes what it resolves changes what it measures.
#
# The PREPEND form, deliberately: whatever the shell already holds stays, after
# the Spyre directories. A conda/CUDA/MKL LD_LIBRARY_PATH must never mask the
# deeptools loader path — the bake opens the dxp store by loader identity, and
# a bake without it opens it under a different identity and WIPES it.
export LD_LIBRARY_PATH="/opt/ibm/spyre/senlib/lib:/opt/ibm/spyre/runtime/lib:/opt/ibm/spyre/deeptools/lib:/opt/ibm/spyre/spyre-comms/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DEEPTOOLS_PATH="/opt/ibm/spyre/deeptools/share"
