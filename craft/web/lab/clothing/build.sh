#!/bin/sh
# Builds cloth.wasm. Needs the wasm32-unknown-unknown target of a rustup toolchain; Homebrew's own rustc has none.
# The page gets the new one only after the clothes that are published have walked, run, reached and raised their arms with it.
#   sh build.sh [ids to try it on, ciara-v8 and henrik-v5 if none]
cd "$(dirname "$0")" && "$(rustup which rustc)" --edition 2021 --crate-type cdylib --target wasm32-unknown-unknown \
  -C opt-level=3 -C target-feature=+simd128 -C panic=abort -C lto=fat -C strip=symbols cloth.rs -o cloth.new.wasm || exit 1
new="$PWD/cloth.new.wasm"
cd ../../.. && [ $# -eq 0 ] && set -- ciara-v8 henrik-v5
if THRUM_OFFLINE=1 OMP_NUM_THREADS=2 .venv/bin/python -m thrum_pipeline.sculpt.joint.clothing.trial "$@" --wasm "$new"
then mv "$new" web/lab/clothing/cloth.wasm && echo "cloth.wasm is new"
else echo "The new solver failed the trial. The page keeps the one it has; the new one is $new"; exit 1
fi
