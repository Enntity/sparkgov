#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build and install sparkgov + hardened systemd unit on a DGX Spark (GB10).
#
# Usage:
#   sudo bash scripts/install.sh [auto|balanced|performance|conservative] [extra sparkgov args...]
set -euo pipefail

PROFILE="${1:-auto}"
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

run_as_build_user() {
  if [[ "$BUILD_USER" != "root" ]]; then
    sudo -u "$BUILD_USER" bash -lc "$1"
  else
    bash -lc "$1"
  fi
}

NEEDS_BUILD=0
if [[ ! -x "$BIN_PATH" ]]; then
  NEEDS_BUILD=1
elif [[ "$REPO_DIR/Cargo.toml" -nt "$BIN_PATH" ]] || [[ -n "$(find "$REPO_DIR/src" -type f -newer "$BIN_PATH" -print -quit 2>/dev/null)" ]]; then
  NEEDS_BUILD=1
fi

if [[ "$NEEDS_BUILD" -eq 1 ]]; then
  if ! command -v cc >/dev/null 2>&1; then
    if command -v apt-get >/dev/null 2>&1; then
      echo "Installing build-essential (C linker required for Rust build)..."
      apt-get update -qq
      apt-get install -y -qq build-essential
    else
      echo "error: C linker (cc) not found; install gcc/build-essential and retry" >&2
      exit 1
    fi
  fi

  # Locate cargo across standard (~/.cargo) and custom (~/.local/rust) layouts.
  RUST_ENV='
    if [[ -z "${RUSTUP_HOME:-}" && -d "$HOME/.local/rust/rustup" && ! -d "$HOME/.rustup" ]]; then
      export RUSTUP_HOME="$HOME/.local/rust/rustup"
    fi
    if [[ -z "${CARGO_HOME:-}" && -d "$HOME/.local/rust/cargo" && ! -d "$HOME/.cargo" ]]; then
      export CARGO_HOME="$HOME/.local/rust/cargo"
    fi
    export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$HOME/.local/rust/cargo/bin:$HOME/.cargo/bin:$PATH"
  '

  if ! run_as_build_user "$RUST_ENV command -v cargo >/dev/null 2>&1"; then
    if ! command -v curl >/dev/null 2>&1; then
      if command -v apt-get >/dev/null 2>&1; then
        echo "Installing curl (needed to bootstrap rustup)..."
        apt-get update -qq
        apt-get install -y -qq curl ca-certificates
      else
        echo "error: cargo not found and curl is unavailable; install Rust (>= 1.75) from https://rustup.rs and retry" >&2
        exit 1
      fi
    fi
    echo "Rust (cargo) not found; installing minimal toolchain via rustup for $BUILD_USER..."
    run_as_build_user "$RUST_ENV curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"
  fi

  echo "Building sparkgov (--release) as $BUILD_USER..."
  run_as_build_user "$RUST_ENV cd $(printf '%q' "$REPO_DIR") && cargo build --release"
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
