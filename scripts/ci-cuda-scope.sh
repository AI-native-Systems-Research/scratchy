#!/usr/bin/env bash
# ⭐ WHETHER A DIFF CAN CHANGE WHAT THE CUDA JOB BUILDS.
#
#   ci-cuda-scope.sh changed <base> <head>
#       The files `git diff <base> <head>` touches, judged as `files` judges them.
#   ci-cuda-scope.sh files
#       Reads one repo-relative path per line on stdin. Prints `cuda=false` only when every path
#       belongs to a crate outside the CUDA workspace's graph, so a PR that changes only such crates
#       skips the CUDA job; `cuda=true` otherwise. It fails closed: a path in no crate (Cargo.lock,
#       clippy.toml, .github/, docs, the CUDA kernels and scripts) runs the job, and so does a path
#       in any crate of the graph.
#
# The graph is cargo's own, not a list kept by hand: the path packages of backends/cuda/Cargo.lock
# (the entries with no `source`), each at the directory whose Cargo.toml names it. A new dependency
# edge changes that lock, which sits in no crate, so the PR adding it runs the job.
set -euo pipefail

# Every crate directory: a Cargo.toml with a [package]. A workspace's own manifest (backends/cuda,
# backends/spyre) declares none, so the files beside it, the kernels and scripts, sit in no crate.
crate_dirs() {
    local manifest
    while IFS= read -r manifest; do
        grep -qx '\[package\]' "$manifest" && echo "${manifest%/Cargo.toml}"
    done < <(git ls-files '*/Cargo.toml')
    return 0
}

cuda_crate_dirs() {
    local names
    names=$(awk '
        /^\[\[package\]\]/ { if (n != "" && !s) print n; n = ""; s = 0 }
        /^name = /         { n = $3; gsub(/"/, "", n) }
        /^source = /       { s = 1 }
        END                { if (n != "" && !s) print n }' backends/cuda/Cargo.lock)
    local dir name
    while IFS= read -r dir; do
        name=$(awk '/^\[/ { p = ($0 == "[package]") } p && /^name = / { gsub(/"/, "", $3); print $3; exit }' "$dir/Cargo.toml")
        [ -n "$name" ] && grep -qxF "$name" <<<"$names" && echo "$dir"
    done < <(crate_dirs)
    return 0
}

files() {
    local paths
    paths=$(cat)
    if [ -z "$paths" ]; then
        echo "no changed files" >&2
        echo cuda=true
        return
    fi
    # Every crate directory, deepest first, so the first one holding a file is its owner.
    local crates cuda
    crates=$(crate_dirs | awk -F/ '{ print NF "\t" $0 }' | sort -rn | cut -f2-)
    cuda=$(cuda_crate_dirs)
    if [ -z "$cuda" ]; then
        echo "found no path package of backends/cuda/Cargo.lock" >&2
        echo cuda=true
        return
    fi
    local file owner dir
    while IFS= read -r file; do
        owner=""
        while IFS= read -r dir; do
            case "$file" in "$dir"/*) owner=$dir; break ;; esac
        done <<<"$crates"
        if [ -z "$owner" ] || grep -qxF "$owner" <<<"$cuda"; then
            echo "the CUDA job builds ${owner:-what is outside every crate}: $file" >&2
            echo cuda=true
            return
        fi
    done <<<"$paths"
    echo "every changed file is in a crate outside the CUDA workspace's graph" >&2
    echo cuda=false
}

case "${1:-}" in
    changed) git diff --name-only --no-renames "$2" "$3" | files ;;
    files) files ;;
    *) echo "usage: $0 changed <base> <head> | files" >&2; exit 2 ;;
esac
