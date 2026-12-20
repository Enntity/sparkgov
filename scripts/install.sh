#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Build and install sparkgov + hardened systemd unit on a DGX Spark (GB10).
#
# Usage:
#   sudo bash scripts/install.sh [balanced|performance|conservative] [extra sparkgov args...]
set -euo pipefail

PROFILE="${1:-balanced}"
shift || true
EXTRA_ARGS="${*:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "error: run with sudo (needed to install /usr/local/bin/sparkgov and systemd unit)" >&2
  exit 1
fi

# Build as the invoking non-root user if SUDO_USER is set so rustup/cargo caches stay intact.
BUILD_USER="${SUDO_USER:-root}"
BIN_PATH="$REPO_DIR/target/release/sparkgov"

if [[ ! -x "$BIN_PATH" ]]; then
  echo "Building sparkgov (--release) as $BUILD_USER..."
  if [[ "$BUILD_USER" != "root" ]]; then
    sudo -u "$BUILD_USER" bash -lc "
      export RUSTUP_HOME=\"\${RUSTUP_HOME:-\$HOME/.local/rust/rustup}\"
      export CARGO_HOME=\"\${CARGO_HOME:-\$HOME/.local/rust/cargo}\"
      export PATH=\"\$CARGO_HOME/bin:\$HOME/.cargo/bin:\$PATH\"
      cd $(printf '%q' "$REPO_DIR")
      cargo build --release
    "
  else
    (cd "$REPO_DIR" && cargo build --release)
  fi
fi

install -m 0755 "$BIN_PATH" /usr/local/bin/sparkgov

# Cleanly stop & disable legacy static 2200 MHz unit and any stray sparkgov process.
if systemctl list-unit-files gpu-clock-cap.service >/dev/null 2>&1; then
  systemctl disable --now gpu-clock-cap.service 2>/dev/null || true
fi
systemctl stop sparkgov.service 2>/dev/null || true
pkill -TERM -x sparkgov 2>/dev/null || true
sleep 0.5

/usr/local/bin/sparkgov print-service --profile "$PROFILE" ${EXTRA_ARGS:+--extra-args "$EXTRA_ARGS"} \
  > /etc/systemd/system/sparkgov.service

systemctl daemon-reload
systemctl enable sparkgov.service >/dev/null
systemctl restart sparkgov.service
sleep 1
systemctl --no-pager --lines=10 status sparkgov.service || true
echo ""
/usr/local/bin/sparkgov status
