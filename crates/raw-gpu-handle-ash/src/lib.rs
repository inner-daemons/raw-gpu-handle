//! # `raw-gpu-handle-ash`
//!
//! Vulkan (`ash`) export and import integration for [`raw_gpu_handle`].
//!
//! Supports:
//! - Physical device identification ([`device_id`]) and capability probing
//!   ([`ExternalCapabilities`]).
//! - Buffers ([`ExportedBuffer`], [`ImportedBuffer`]) via `OPAQUE_FD`,
//!   `DMA_BUF_EXT`, `OPAQUE_WIN32`, `D3D12_RESOURCE`, and `D3D12_HEAP`.
//! - Textures ([`ExportedTexture`], [`ImportedTexture`]), including Linux
//!   DMA-BUF with explicit DRM format modifiers and multi-planar video formats
//!   (`NV12`, `P010`, `YU12`).
//! - Timeline and binary semaphores ([`ExportedSemaphore`],
//!   [`ImportedSemaphore`]) via `OPAQUE_FD`, `SYNC_FD`, `OPAQUE_WIN32`, and
//!   `D3D12_FENCE`.

#![deny(missing_debug_implementations)]
#![warn(missing_docs)]

pub mod buffer;
pub mod conv;
pub mod device;
pub mod error;
pub mod memory;
pub mod os_handle;
pub mod sync;
pub mod texture;

pub use buffer::{ExportedBuffer, ImportedBuffer};
pub use device::{
    ExternalCapabilities, ExternalMemorySupport, device_id, find_memory_type_index,
    query_drm_format_modifiers, query_external_buffer_support, query_external_image_support,
};
pub use error::Error;
pub use os_handle::OwnedOsHandle;
pub use raw_gpu_handle;
pub use sync::{ExportedSemaphore, ImportedSemaphore};
pub use texture::{ExportedTexture, ImportedTexture, TextureCreateParams, cmd_transition_image};
