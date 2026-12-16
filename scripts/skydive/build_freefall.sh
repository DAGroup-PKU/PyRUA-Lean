#!/usr/bin/env bash
# Build the SimPipe workers from a pinned Freefall commit and local simulation sources.
set -euo pipefail

usage() {
    echo "Usage: $0 [--offline | --fetch]"
    echo 'Default: --offline. Set FREEFALL_SCTP_CRATE to a local webrtc-sctp-0.17.4.crate'
    echo 'if the archive is not cached. FREEFALL_SOURCE can name a local Freefall Git checkout.'
}

cargo_flags=(--offline)
case "${1:---offline}" in
    --offline) ;;
    --fetch) cargo_flags=() ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi

fail() { echo "error: $*" >&2; exit 1; }
for program in cargo pkg-config gcc cmake patch tar sha256sum git; do
    command -v "$program" >/dev/null || fail "missing build prerequisite: $program"
done
export CMAKE_POLICY_VERSION_MINIMUM="${CMAKE_POLICY_VERSION_MINIMUM:-3.5}"
if [[ -z ${LIBCLANG_PATH:-} ]]; then
    for lib in /usr/lib/llvm-*/lib/libclang.so* /usr/lib/*/libclang-[0-9]*.so*; do
        if [[ -f $lib ]]; then export LIBCLANG_PATH="${lib%/*}"; break; fi
    done
fi
if [[ -z ${BINDGEN_EXTRA_CLANG_ARGS:-} ]]; then
    gcc_include=$(gcc -print-file-name=include)
    export BINDGEN_EXTRA_CLANG_ARGS="-isystem $gcc_include"
fi

# This path dependency is outside Cargo's registry verification. Match the pin in
# Freefall's scripts/prepare-deps.{sh,ps1} before extracting even a cached crate.
crate=webrtc-sctp-0.17.4
sha256=63663ed573f60ef26e6cf9e6ccf0f1350daba1ec0e9fc13f9b552159ceec8f9a
archive=${FREEFALL_SCTP_CRATE:-}
if [[ -z $archive ]]; then
    for cached in "${CARGO_HOME:-$HOME/.cargo}"/registry/cache/*/"$crate.crate"; do
        if [[ -f $cached ]]; then archive=$cached; break; fi
    done
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../third_party/skydive-freefall" && pwd)
deps=$root/.deps
[[ ! -L $deps ]] || fail '.deps must not be a symlink'
mkdir -p -- "$deps"
stage=$(mktemp -d "$deps/.prepare.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
revision=ddb6e899aea7ecb4f1964348f37c77e47e961743
upstream=${FREEFALL_SOURCE:-$deps/freefall.git}
if ! git -C "$upstream" cat-file -e "$revision^{commit}" 2>/dev/null; then
    [[ -z ${FREEFALL_SOURCE:-} ]] || fail "FREEFALL_SOURCE does not contain $revision"
    (( ${#cargo_flags[@]} == 0 )) || fail 'Freefall not cached; use --fetch or set FREEFALL_SOURCE'
    git init --quiet --bare "$upstream"
    git -C "$upstream" fetch --no-tags --depth=1 https://github.com/colonelpanic8/freefall.git "$revision"
fi
work=$stage/freefall
mkdir -p "$work/.deps"
git -C "$upstream" archive "$revision" Cargo.toml Cargo.lock LICENSE src contrib reserve-stream-zero.patch |
    tar -xf - -C "$work"
patch -d "$work" -p1 --batch --fuzz=0 < "$root/sim-pipe.patch"
cp -R "$root/src/." "$work/src/"

if [[ -z $archive && -f $deps/$crate.crate ]]; then archive=$deps/$crate.crate; fi
if [[ -z $archive ]]; then
    (( ${#cargo_flags[@]} == 0 )) || fail "missing $crate.crate; set FREEFALL_SCTP_CRATE or use --fetch"
    archive=$stage/$crate.crate
    curl -q --fail --silent --show-error --output "$archive" \
        "https://static.crates.io/crates/webrtc-sctp/$crate.crate"
fi
[[ -f $archive ]] || fail "not a regular file: $archive"
actual=$(sha256sum < "$archive")
[[ ${actual%% *} == "$sha256" ]] || fail "SHA-256 mismatch for $crate.crate"
tar -xzf "$archive" -C "$work/.deps"
mv "$work/.deps/$crate" "$work/.deps/webrtc-sctp"
patch -d "$work/.deps/webrtc-sctp" -p1 --batch --fuzz=0 < "$work/reserve-stream-zero.patch"
if [[ $archive == "$stage/$crate.crate" ]]; then
    mv -nT -- "$archive" "$deps/$crate.crate"
fi

cd -- "$work"
cargo build --release --locked "${cargo_flags[@]}" --target-dir "$root/target" \
    --bin freefall --bin freefall-rtc
