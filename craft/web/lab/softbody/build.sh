#!/bin/sh
# Rebuild the flesh solver for the browser. Needs the rustup toolchain that has the wasm target; the version matches engine/rust-toolchain.toml.
set -e
cd "$(dirname "$0")"
RUSTC=${RUSTC:-$HOME/.rustup/toolchains/1.100.1-aarch64-apple-darwin/bin/rustc}
"$RUSTC" --edition 2021 -O -C panic=abort -C strip=symbols -C target-feature=+simd128 --crate-type cdylib --target wasm32-unknown-unknown -o flesh.wasm flesh.rs
ls -l flesh.wasm
