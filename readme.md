# `raw-gpu-handle`

A Rust ecosystem for sharing GPU resources (memory, buffers, textures, Linux DMA-BUFs, multi-planar video surfaces, and synchronization primitives) across graphics and compute APIs — including **Vulkan (`ash`)**, **`wgpu`**, **Direct3D 12 (`windows`)**, **CUDA**, and **Metal**.

Inspired by [`raw-window-handle`](https://crates.io/crates/raw-window-handle), the core [`raw-gpu-handle`](crates/raw-gpu-handle) crate is `#![no_std]` and **zero-dependency**, providing a minimal portable vocabulary of raw handles, descriptors, and device/color metadata while backend integration crates handle the API-specific export/import mechanics.

## Workspace Crates

| Crate | Purpose |
|---|---|
| [`raw-gpu-handle`](crates/raw-gpu-handle) | `#![no_std]`, zero-dependency core types: `DeviceId`, `RawMemoryHandle`, `RawSyncHandle`, `BufferDescriptor`, `TextureDescriptor` (with DMA-BUF modifiers & multi-planar layouts), `ColorInfo` / `VisibleRect` (for YUV / WebGPU `ExternalTexture`), `SyncDescriptor`, and lightweight traits (`HasDeviceId`, `HasRawMemoryHandle`, `HasRawSyncHandle`). |
| [`raw-gpu-handle-ash`](crates/raw-gpu-handle-ash) | Vulkan (`ash`) export & import for buffers, textures, Linux DMA-BUFs (`VK_EXT_external_memory_dma_buf` + `VK_EXT_image_drm_format_modifier`), multi-planar video formats (`NV12`, `P010`, `YU12`), timeline & binary/`sync_file` semaphores, capability probing, and layout/queue-family barriers. |
| [`raw-gpu-handle-wgpu`](crates/raw-gpu-handle-wgpu) | `wgpu` integration on Vulkan and Direct3D 12: interop-enabled `create_device`, buffer & texture export/import, layout-preserving import (`create_texture_from_hal`), **WebGPU `ExternalTexture`** (`import_external_texture` for zero-copy `NV12` / `RGBA` / `YU12` sampling via `texture_external`), and `ExternalSemaphore`. |
| [`raw-gpu-handle-d3d12`](crates/raw-gpu-handle-d3d12) | Direct3D 12 (`windows` crate) export & import for shared committed resources (`D3D12ResourceNt`), placed heap resources (`D3D12HeapNt`), and timeline fences (`D3D12FenceNt`), works with `windows` 0.58 – 0.101: pick exactly one `windows-0-XX` Cargo feature (e.g. `features = ["windows-0-61"]`). |

## Examples

- [`examples/basic-interop`](examples/basic-interop): End-to-end verification of `wgpu` ↔ `wgpu` shared buffers, `ash` → `wgpu` RGBA textures, Linux DMA-BUF textures, and external timeline semaphores.
  ```bash
  cargo run -p basic-interop
  ```
- [`examples/ash-video-to-wgpu`](examples/ash-video-to-wgpu): Zero-copy video decode pipeline in `ash` (probes `VK_KHR_video_decode_h264` capabilities and produces macroblock-padded `320x192` → `320x180` BT.709 limited-range **NV12** frames) imported directly into **`wgpu::ExternalTexture`** and rendered with WGSL `texture_external` + `textureSampleBaseClampToEdge`.
  ```bash
  cargo run -p ash-video-to-wgpu
  # Optionally save the rendered RGB frame:
  cargo run -p ash-video-to-wgpu -- --save-ppm decoded.ppm
  ```

## Supported Platforms & Handle Kinds

| Platform | Memory Handles | Sync Handles | Target APIs |
|---|---|---|---|
| **Linux / Unix** | `OpaqueFd` (`OPAQUE_FD`), `DmaBufFd` (`DMA_BUF_EXT` + DRM modifiers) | `OpaqueFd` (timeline / binary), `SyncFd` (`sync_file`) | Vulkan (`ash`), `wgpu`, CUDA, VA-API / V4L2 / DRM / Wayland |
| **Windows** | `Win32OpaqueNt`, `Win32OpaqueKmt`, `D3D12ResourceNt`, `D3D12HeapNt`, `D3D11TextureNt` | `Win32OpaqueNt`, `D3D12FenceNt` | Vulkan (`ash`), `wgpu` (Vulkan & DX12), Direct3D 12, CUDA |
| **macOS / iOS** | `IoSurface`, `MetalTexture`, `MetalBuffer` (vocabulary types ready for `VK_EXT_metal_objects` / Metal) | `MetalSharedEvent` | Metal, Vulkan (MoltenVK / KosmicKrisp) |

## Safety & Interop Rules

Sharing GPU memory across APIs or logical devices is always `unsafe`:

1. **Physical device & driver matching**: `DeviceId` carries `device_uuid`, `driver_uuid`, `luid`, and `node_mask`. Driver-opaque handles (`OpaqueFd`, `Win32OpaqueNt`, `Win32OpaqueKmt`) require `DeviceId::is_same_driver`; cross-API handles (`DmaBufFd`, `D3D12ResourceNt`, `D3D12FenceNt`) require `DeviceId::is_same_device`.
2. **OS handle ownership**:
   - On Unix, Vulkan `vkAllocateMemory` / `vkImportSemaphoreFdKHR` **consumes** the FD on success. `raw-gpu-handle-ash` and `raw-gpu-handle-wgpu` automatically duplicate borrowed FDs with `F_DUPFD_CLOEXEC` before importing so your exported descriptors remain valid and reusable.
   - On Windows, Win32 NT `HANDLE`s are **not** consumed on import; the exporter's RAII guard closes the handle via `CloseHandle` on drop.
3. **Explicit synchronization**: Sharing memory does not imply GPU execution ordering. Synchronize cross-device/cross-API handoffs with `SyncDescriptor` (timeline semaphores / D3D12 shared fences / `sync_file`s) and appropriate image layout transitions (`TextureLayout`).
4. **No CPU mapping of external allocations**: Exported/imported memory should not be mapped through `wgpu` (`MAP_READ` / `MAP_WRITE`); stage copies through a device-local transfer buffer when CPU readback is needed.

## License

Licensed under either of

* Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
* MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.