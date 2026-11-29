#!/usr/bin/env bash
# Operation Polaris Ω — Clean-Checkout & Standalone Organelle Reconstruction (§7 & §12).
# Clones EXCLUSIVELY from verified Git bundles into an isolated temp directory, builds &
# tests every standalone organelle (`graphapp`, `lowland`, `babel`) with `luci2ota` absent,
# and then builds & tests the complete composed `luci2ota` workspace.
set -euo pipefail

BUNDLE_DIR="${1:-/home/antigravity/polaris-omega-bundles}"
WORK="$(mktemp -d /tmp/polaris-omega-clean-repro-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

echo "[1/5] Verifying Git bundles in $BUNDLE_DIR..."
for b in luci2ota graphapp lowland babel; do
  git bundle verify "$BUNDLE_DIR/${b}-omega.bundle" >/dev/null
done

echo "[2/5] Reconstructing & testing standalone graphapp (zero-dep std-only, no luci2ota)..."
git clone -q "$BUNDLE_DIR/graphapp-omega.bundle" "$WORK/graphapp"
(cd "$WORK/graphapp" && cargo test --release -q)

echo "[3/5] Reconstructing & testing standalone lowland (zero-dep std-only, no luci2ota)..."
git clone -q "$BUNDLE_DIR/lowland-omega.bundle" "$WORK/lowland"
(cd "$WORK/lowland" && cargo test --release -q)

echo "[4/5] Reconstructing & testing standalone babel (zero-dep std-only, no luci2ota)..."
git clone -q "$BUNDLE_DIR/babel-omega.bundle" "$WORK/babel"
(cd "$WORK/babel" && cargo test --release -q && cargo run --release -q -- run --batch repro-smoke >/dev/null)

echo "[5/5] Reconstructing & testing full composed luci2ota workspace..."
git clone -q "$BUNDLE_DIR/luci2ota-omega.bundle" "$WORK/luci2ota"
(cd "$WORK/luci2ota" && cargo test --workspace --release -q)

echo "CLEAN_RECONSTRUCTION_STATUS=INDEPENDENTLY_REPRODUCED"
