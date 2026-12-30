//! Error types for `raw-gpu-handle-wgpu`.

use raw_gpu_handle::{MemoryHandleKind, SyncHandleKind, TextureFormat};
use thiserror::Error;

/// Errors returned by `wgpu` external resource interop operations.
#[derive(Debug, Error)]
pub enum Error {
    /// The `wgpu` backend does not support external GPU handle interop for this operation.
    #[error("unsupported wgpu backend for external handle interop")]
    UnsupportedBackend,

    /// Underlying Vulkan (`raw-gpu-handle-ash`) error.
    #[error("Vulkan interop error: {0}")]
    Ash(#[from] raw_gpu_handle_ash::Error),

    /// Underlying Direct3D 12 (`raw-gpu-handle-d3d12`) error.
    #[cfg(windows)]
    #[error("Direct3D 12 interop error: {0}")]
    D3d12(#[from] raw_gpu_handle_d3d12::Error),

    /// Direct Win32 / COM error on Windows.
    #[cfg(windows)]
    #[error("Win32 error: {0}")]
    Windows(#[from] windows::core::Error),

    /// `wgpu` device creation failed.
    #[error("wgpu request_device failed: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),

    /// `wgpu-hal` device creation failed.
    #[error("wgpu-hal device error: {0}")]
    HalDevice(#[from] wgpu::hal::DeviceError),

    /// Texture format cannot be represented or imported in `wgpu`.
    #[error("unsupported texture format for wgpu interop: {0:?}")]
    UnsupportedFormat(TextureFormat),

    /// `wgpu::TextureFormat` has no mapping in `raw-gpu-handle`.
    #[error("unsupported wgpu::TextureFormat for export: {0:?}")]
    UnsupportedWgpuFormat(wgpu::TextureFormat),

    /// External memory handle kind is unsupported on the active backend.
    #[error("unsupported external memory handle kind: {0:?}")]
    UnsupportedMemoryHandleKind(MemoryHandleKind),

    /// External sync handle kind is unsupported on the active backend.
    #[error("unsupported external sync handle kind: {0:?}")]
    UnsupportedSyncHandleKind(SyncHandleKind),

    /// Required `wgpu::Features` flag was not enabled on the `wgpu::Device`.
    #[error("missing required wgpu device feature: {0}")]
    MissingFeature(&'static str),

    /// Invalid descriptor or argument.
    #[error("invalid descriptor: {0}")]
    InvalidDescriptor(&'static str),
}
