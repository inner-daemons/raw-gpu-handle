//! Error types for `raw-gpu-handle-ash`.

use ash::vk;
use raw_gpu_handle::{MemoryHandleKind, SyncHandleKind, TextureFormat};
use thiserror::Error;

/// Errors returned by Vulkan (`ash`) external resource export/import operations.
#[derive(Debug, Error)]
pub enum Error {
    /// Underlying Vulkan call failed.
    #[error("Vulkan error: {0}")]
    Vulkan(#[from] vk::Result),

    /// Operating system I/O error (e.g., duplicating a file descriptor).
    #[error("OS I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Physical device or driver mismatch between exporter and importer.
    #[error("incompatible GPU device or driver for handle import")]
    IncompatibleDevice,

    /// Requested external memory handle kind is unsupported on this platform or driver.
    #[error("unsupported external memory handle kind: {0:?}")]
    UnsupportedMemoryHandleKind(MemoryHandleKind),

    /// Requested external synchronization handle kind is unsupported on this platform or driver.
    #[error("unsupported external sync handle kind: {0:?}")]
    UnsupportedSyncHandleKind(SyncHandleKind),

    /// Texture format is unsupported for this operation.
    #[error("unsupported texture format: {0:?}")]
    UnsupportedFormat(TextureFormat),

    /// Could not find a Vulkan memory type matching allocation and external handle requirements.
    #[error("no suitable Vulkan memory type found (required bits: {type_bits:#x})")]
    NoSuitableMemoryType {
        /// Memory type bitmask that had no matching candidate.
        type_bits: u32,
    },

    /// A required Vulkan extension is not enabled or supported.
    #[error("required Vulkan extension is unavailable: {0}")]
    MissingExtension(&'static str),

    /// Exported handle returned by the driver was invalid (e.g. negative FD or null HANDLE).
    #[error("driver returned an invalid external OS handle")]
    InvalidHandle,

    /// Disjoint multi-plane external memory handles are not supported by this entry point.
    #[error("disjoint per-plane external handles are not yet supported")]
    DisjointPlanesUnsupported,

    /// Invalid descriptor parameter (e.g. zero size or missing plane layouts).
    #[error("invalid resource descriptor: {0}")]
    InvalidDescriptor(&'static str),
}
