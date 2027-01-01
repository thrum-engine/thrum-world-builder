#!/bin/sh
# Builds hair.wasm for the browser, or with an argument the native library hair.py settles styles with.
# Needs the wasm32-unknown-unknown target of a rustup toolchain; Homebrew's own rustc has none.
cd "$(dirname "$0")" || exit 1
# With `linux <file.a>` it makes a static library for a rented machine, which links it into libhair.so with its own gcc (hair_scalp.py, Solver).
if [ "$1" = linux ]; then exec "$(rustup which rustc)" --edition 2021 --crate-type staticlib --target x86_64-unknown-linux-gnu -C opt-level=3 -C target-cpu=x86-64-v3 -C panic=abort -C relocation-model=pic hair.rs -o "$2"; fi
if [ -n "$1" ]; then exec rustc --edition 2021 --crate-type cdylib -C opt-level=3 -C target-cpu=native -C panic=abort hair.rs -o "$1"; fi
"$(rustup which rustc)" --edition 2021 --crate-type cdylib --target wasm32-unknown-unknown \
  -C opt-level=3 -C target-feature=+simd128 -C panic=abort -C lto=fat -C strip=symbols hair.rs -o hair.wasm
