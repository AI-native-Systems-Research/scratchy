#!/usr/bin/env bash
# ⭐ WHETHER A DIFF CAN CHANGE WHAT A BACKEND'S CI JOBS BUILD.
#
#   ci-scope.sh <name> changed <base> <head> <scope>...
#       The files `git diff <base> <head>` touches, judged as `files` judges them.
#   ci-scope.sh <name> files <scope>...
#       Reads one repo-relative path per line on stdin. Prints `<name>=false` only when every path
#       belongs to a crate outside the scope, so a PR that changes only such crates skips the
#       backend's jobs; `<name>=true` otherwise. It fails closed: a path in no crate (Cargo.lock,
#       clippy.toml, .github/, docs) runs the jobs, and so does a path in any crate of the scope.
#       A path in no crate under backends/<b>/ counts only for <b> (see files).
#   ci-scope.sh <name> lock <scope>...
#       Run last in a job the scope gates. Fails if the job compiled a crate of another backend
#       workspace outside the scope, so a new dependency edge into one turns the job red. CI's
#       rust-cache drops workspace crates' build output, so a `.fingerprint` entry is this job's.
#
# A scope is a workspace's Cargo.lock or a directory. A lock's crates are cargo's own graph, not a
# list kept by hand: its path packages (the entries with no `source`), each at the directory whose
# Cargo.toml names it. A new dependency edge changes that lock, which sits in no crate, so the PR
# adding it runs the jobs. A directory's crates are the ones under it.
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

pkg_name() {
    awk '/^\[/ { p = ($0 == "[package]") } p && /^name = / { gsub(/"/, "", $3); print $3; exit }' "$1/Cargo.toml"
}

lock_crate_dirs() {
    local names
    names=$(awk '
        /^\[\[package\]\]/ { if (n != "" && !s) print n; n = ""; s = 0 }
        /^name = /         { n = $3; gsub(/"/, "", n) }
        /^source = /       { s = 1 }
        END                { if (n != "" && !s) print n }' "$1")
    local dir name
    while IFS= read -r dir; do
        name=$(pkg_name "$dir")
        [ -n "$name" ] && grep -qxF "$name" <<<"$names" && echo "$dir"
    done < <(crate_dirs)
    return 0
}

scope_crate_dirs() {
    local s
    for s in "$@"; do
        case "$s" in
            *Cargo.lock) lock_crate_dirs "$s" ;;
            *) crate_dirs | grep "^$s/" || true ;;
        esac
    done
}

backend_file() {
    local file=$1 b s
    shift
    b=${file#backends/}
    b=backends/${b%%/*}
    for s in "$@"; do
        [ "$s" = "$b/Cargo.lock" ] && return 0
        case "$file" in "$s"/*) return 0 ;; esac
        case "$file:$s" in "$b/Cargo.toml:$b"/* | "$b/Cargo.lock:$b"/*) return 0 ;; esac
    done
    return 1
}

files() {
    local name=$1
    shift
    local paths
    paths=$(cat)
    if [ -z "$paths" ]; then
        echo "no changed files" >&2
        echo "$name=true"
        return
    fi
    # Every crate directory, deepest first, so the first one holding a file is its owner.
    local crates scope
    crates=$(crate_dirs | awk -F/ '{ print NF "\t" $0 }' | sort -rn | cut -f2-)
    scope=$(scope_crate_dirs "$@")
    if [ -z "$scope" ]; then
        echo "found no crate in $*" >&2
        echo "$name=true"
        return
    fi
    local file owner dir
    while IFS= read -r file; do
        owner=""
        while IFS= read -r dir; do
            case "$file" in "$dir"/*) owner=$dir; break ;; esac
        done <<<"$crates"
        # A file in no crate under backends/<b>/ counts only for <b>'s scope.
        if [ -z "$owner" ] && [[ $file == backends/*/* ]] && ! backend_file "$file" "$@"; then
            continue
        fi
        if [ -z "$owner" ] || grep -qxF "$owner" <<<"$scope"; then
            echo "the $name jobs build ${owner:-what is outside every crate}: $file" >&2
            echo "$name=true"
            return
        fi
    done <<<"$paths"
    echo "every changed file is in a crate outside the $name scope" >&2
    echo "$name=false"
}

lock() {
    local name=$1 scope lock b names="" dir compiled
    shift
    scope=$(scope_crate_dirs "$@")
    for lock in backends/*/Cargo.lock; do
        [[ " $* " == *" $lock "* ]] && continue
        b=${lock%/Cargo.lock}
        while IFS= read -r dir; do
            grep -qxF "$dir" <<<"$scope" || names+="${names:+|}$(pkg_name "$dir")"
        done < <(lock_crate_dirs "$lock" | grep "^$b/")
    done
    compiled=$(find target backends/*/target -mindepth 3 -maxdepth 3 -type d -path '*/.fingerprint/*' 2>/dev/null \
        | grep -E "/\.fingerprint/($names)-[0-9a-f]{16}\$" || true)
    if [ -n "$compiled" ]; then
        echo "this job compiled a crate outside the $name scope, so a PR changing only it would skip this job:" >&2
        echo "$compiled" >&2
        exit 1
    fi
    echo "compiled none of: ${names//|/, }"
}

name=${1:-}
case "${2:-}" in
    changed) base=$3 head=$4; shift 4; git diff --name-only --no-renames "$base" "$head" | files "$name" "$@" ;;
    files) shift 2; files "$name" "$@" ;;
    lock) shift 2; lock "$name" "$@" ;;
    *) echo "usage: $0 <name> changed <base> <head> <scope>... | <name> files|lock <scope>..." >&2; exit 2 ;;
esac
