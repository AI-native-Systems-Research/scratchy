# The scratchy CUDA runtime image: the `cuda` binary on CUDA's base image, one image per model (the
# model is fixed when the binary is compiled). nvcc builds the binary but does not run it: the
# binary links libcuda.so.1 (the node's driver, which GKE mounts at /usr/local/nvidia), libstdc++
# and glibc, with cudart and the kernels linked in statically. So this file only COPYs.
#
# The binary is the one e2e.sh builds and keeps as /results/cuda-b (`nvcc,serve,bench,model/<stem>,
# quant/fp8-dynamic-per-channel`; its sha256 and size are in binary-b.json). From a directory
# holding it, renamed to `cuda`:
#   docker build --platform linux/amd64 -f backends/cuda/scripts/Dockerfile \
#     -t "$SCRATCHY_IMAGE_REPO:<sha8>-<stem>" <dir>        # the tag start.sh and images.sh read
FROM --platform=linux/amd64 nvidia/cuda:12.9.1-base-ubuntu22.04
COPY cuda /usr/local/bin/cuda
