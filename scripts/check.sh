#!/usr/bin/env bash
# Portable checks by default. Each optional runtime check requires its driver.
set -euo pipefail
cd "$(dirname "$0")/.."

cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="${RUSTDOCFLAGS:-} -D warnings" cargo doc --locked --workspace --no-deps
cargo test --locked --workspace

for target in "$@"; do
    cargo clippy --locked --workspace --all-targets --target "$target" -- -D warnings
done

if [[ ${RGH_VULKAN:-0} == 1 ]]; then
    # Keep capability-specific tests separate. No silent fallback to a
    # software mock or to a different semaphore type.
    cargo test --locked -p demo -p raw-gpu-handle-wgpu -- --ignored --nocapture --skip two_device_handoff --skip ipc_binary_handoff --skip timeline_queue
fi
if [[ ${RGH_METAL:-0} == 1 ]]; then
    [[ $(uname -s) == Darwin ]] || { echo "Metal requires macOS" >&2; exit 1; }
    cargo run --locked -p demo
fi
for kind in binary timeline; do
    case "$kind" in
        binary) driver=${RGH_BINARY_ICD:-} ;;
        timeline) driver=${RGH_TIMELINE_ICD:-} ;;
    esac
    if [[ -n $driver ]]; then
        VK_DRIVER_FILES="$driver" RGH_REQUIRE_SEMAPHORE=1 cargo test --locked \
            -p raw-gpu-handle-ash --test semaphore "${kind}_payload" -- --exact --ignored --nocapture
    fi
done
if [[ -n ${RGH_BINARY_ICD:-} ]]; then
    VK_DRIVER_FILES="$RGH_BINARY_ICD" RGH_QUEUE_EXTERNAL=1 cargo test --locked \
        -p raw-gpu-handle-wgpu --test queue -- --ignored --nocapture --skip timeline_queue
fi
if [[ -n ${RGH_QUEUE_TIMELINE_ICD:-} ]]; then
    VK_DRIVER_FILES="$RGH_QUEUE_TIMELINE_ICD" cargo test --locked \
        -p raw-gpu-handle-wgpu --test queue timeline_queue -- --exact --ignored --nocapture
fi
