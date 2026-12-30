//! # `raw-gpu-handle-wgpu`
//!
//! `wgpu` integration for [`raw_gpu_handle`], bridging `wgpu` with Vulkan
//! (`ash`), Direct3D 12, CUDA, and Linux DMA-BUF.
//!
//! ## Features
//! - **Adapter capability & device matching**: [`adapter_capabilities`],
//!   [`adapter_device_id`], [`device_id`], and [`create_device`] (which enables
//!   all supported Vulkan external memory & semaphore extensions).
//! - **Buffers**: [`create_exportable_buffer`] and [`import_buffer`] on Vulkan
//!   (`OPAQUE_FD`, `DMA_BUF_EXT`, `OPAQUE_WIN32`, `D3D12_RESOURCE`) and D3D12.
//! - **Textures & DMA-BUF**: [`create_exportable_texture`] and
//!   [`import_texture`], preserving handoff layouts and supporting multi-planar
//!   `NV12` / `P010` video surfaces.
//! - **WebGPU `ExternalTexture`**: [`import_external_texture`] and
//!   [`build_external_texture_descriptor`] for zero-copy YCbCr video sampling
//!   in WGSL (`texture_external` + `textureSampleBaseClampToEdge`).
//! - **Synchronization**: [`ExternalSemaphore`] supporting timeline semaphores,
//!   D3D12 shared fences, and binary semaphores / `sync_file`s.

#![deny(missing_debug_implementations)]
#![warn(missing_docs)]

pub mod adapter;
pub mod buffer;
pub mod conv;
pub mod error;
pub mod external_texture;
pub mod sync;
pub mod texture;

pub use adapter::{
    AdapterCapabilities, adapter_capabilities, adapter_device_id, create_device, device_id,
};
pub use buffer::{ExportedBuffer, create_exportable_buffer, import_buffer};
pub use error::Error;
pub use external_texture::{
    ImportedExternalTexture, ImportedVideoTexture, build_external_texture_descriptor,
    create_external_texture_from_planes, import_external_texture, import_video_texture,
};
pub use raw_gpu_handle;
pub use sync::ExternalSemaphore;
pub use texture::{ExportedTexture, create_exportable_texture, import_texture};
