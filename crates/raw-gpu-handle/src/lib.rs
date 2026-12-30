//! # `raw-gpu-handle`
//!
//! A `#![no_std]`, zero-dependency vocabulary crate for sharing GPU resources
//! (memory, buffers, textures, DMA-BUFs, video surfaces, and synchronization
//! primitives) across graphics and compute APIs such as Vulkan (`ash`), `wgpu`,
//! Direct3D 12, CUDA, and Metal.
//!
//! Inspired by `raw-window-handle`, this crate intentionally contains **only**
//! portable handle types, descriptors, and minimal traits. Actual API calls
//! live in backend integration crates (e.g. `raw-gpu-handle-ash`,
//! `raw-gpu-handle-wgpu`, `raw-gpu-handle-d3d12`).
//!
//! ## Safety Model
//!
//! Sharing GPU resources across API or device boundaries is inherently
//! `unsafe`: the type system cannot verify cross-API lifetimes, driver
//! compatibility, or GPU queue synchronization. Consumers and exporters MUST
//! uphold the following invariants:
//!
//! 1. **Device / driver matching**: Verify [`DeviceId::is_same_driver`] for
//!    driver-opaque handles (`OpaqueFd`, `Win32OpaqueNt`, `Win32OpaqueKmt`) or
//!    [`DeviceId::is_same_device`] for cross-API handles (`DmaBufFd`,
//!    `D3D12ResourceNt`, `D3D12HeapNt`, `D3D12FenceNt`).
//! 2. **Lifetime**: The exporting allocation must remain valid for the entire
//!    duration any importer holds or executes GPU work against it, unless the
//!    OS kernel reference-counts the backing object (as with POSIX FDs and
//!    Windows NT handles).
//! 3. **Handle ownership**: Follow OS handle rules documented in [`handle`]
//!    (POSIX FDs transfer ownership on Vulkan import; Win32 NT handles do not).
//! 4. **Explicit synchronization**: Sharing memory does *not* imply execution
//!    ordering. Use [`SyncDescriptor`] (timeline semaphores / D3D12 fences /
//!    `sync_file`s) and proper image layout / queue-family transitions when
//!    passing data between APIs or logical devices.

#![no_std]
#![deny(missing_debug_implementations)]
#![warn(missing_docs)]

#[cfg(feature = "std")]
extern crate std;

pub mod color;
pub mod device;
pub mod handle;
pub mod resource;
pub mod sync;

pub use color::{ColorInfo, ColorRange, TransferFunction, VisibleRect, YuvColorSpace};
pub use device::DeviceId;
pub use handle::{
    MemoryHandleKind, MetalObjectHandle, RawFdHandle, RawMemoryHandle, RawSyncHandle,
    SyncHandleKind, Win32Handle,
};
pub use resource::{
    BufferDescriptor, BufferUsage, DRM_FORMAT_MOD_INVALID, DRM_FORMAT_MOD_LINEAR, MAX_PLANES,
    MemoryDescriptor, PlaneLayout, TextureDescriptor, TextureDimension, TextureFormat,
    TextureLayout, TextureTiling, TextureUsage, fourcc,
};
pub use sync::{SyncDescriptor, SyncKind};

/// Error returned when a resource cannot yield a raw GPU interop handle.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HandleError {
    /// The backend or platform does not support exporting a raw handle for this resource.
    Unsupported,
    /// The resource was not created with external sharing enabled.
    NotExportable,
    /// The requested handle kind is incompatible with this resource.
    IncompatibleHandleKind,
}

impl core::fmt::Display for HandleError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Unsupported => f.write_str("external GPU handles are unsupported on this backend"),
            Self::NotExportable => f.write_str("GPU resource was not created as exportable"),
            Self::IncompatibleHandleKind => {
                f.write_str("requested external handle kind is incompatible with this resource")
            }
        }
    }
}

impl core::error::Error for HandleError {}

/// Implemented by GPU devices, adapters, or resource owners that can identify
/// their physical GPU and driver.
pub trait HasDeviceId {
    /// Returns the physical device / driver identity.
    fn device_id(&self) -> DeviceId;
}

/// Implemented by exportable GPU memory, buffers, or textures that can produce
/// a non-owning [`RawMemoryHandle`].
pub trait HasRawMemoryHandle {
    /// Returns the raw external memory handle for this resource.
    fn raw_memory_handle(&self) -> Result<RawMemoryHandle, HandleError>;
}

/// Implemented by exportable GPU semaphores or fences that can produce a
/// non-owning [`RawSyncHandle`].
pub trait HasRawSyncHandle {
    /// Returns the raw external synchronization handle for this primitive.
    fn raw_sync_handle(&self) -> Result<RawSyncHandle, HandleError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_id_matching() {
        let vk_a = DeviceId::from_vulkan_uuids([1; 16], [2; 16]).with_luid([3; 8], 1);
        let vk_b = DeviceId::from_vulkan_uuids([1; 16], [2; 16]);
        let vk_diff_driver = DeviceId::from_vulkan_uuids([1; 16], [9; 16]);
        let d3d12_same = DeviceId::from_luid(u32::from_le_bytes([3; 4]), i32::from_le_bytes([3; 4]), 1);
        let d3d12_other = DeviceId::from_luid(42, 0, 1);

        assert!(vk_a.is_same_device(&vk_b));
        assert!(vk_a.is_same_driver(&vk_b));
        assert!(vk_a.is_same_device(&vk_diff_driver));
        assert!(!vk_a.is_same_driver(&vk_diff_driver));
        assert!(vk_a.is_same_device(&d3d12_same));
        assert!(vk_a.is_same_driver(&d3d12_same));
        assert!(!vk_a.is_same_device(&d3d12_other));
        assert!(!DeviceId::new().is_same_device(&vk_a));
    }

    #[test]
    fn handle_validation() {
        assert!(RawFdHandle::new(-1).is_none());
        assert_eq!(RawFdHandle::new(0).unwrap().as_raw_fd(), 0);
        assert!(Win32Handle::new(0).is_none());
        assert!(Win32Handle::new(-1).is_none());
        assert_eq!(Win32Handle::new(0x1234).unwrap().as_raw(), 0x1234);
    }

    #[test]
    fn drm_fourcc_roundtrip() {
        for fmt in [
            TextureFormat::R8Unorm,
            TextureFormat::Rg8Unorm,
            TextureFormat::Rgba8Unorm,
            TextureFormat::Bgra8Unorm,
            TextureFormat::Rgb10a2Unorm,
            TextureFormat::Rgba16Float,
            TextureFormat::Nv12,
            TextureFormat::P010,
            TextureFormat::Yu12,
        ] {
            let code = fmt.drm_fourcc().expect("expected DRM fourcc");
            assert_eq!(TextureFormat::from_drm_fourcc(code), Some(fmt));
        }
        assert!(TextureFormat::Nv12.is_multi_planar());
        assert_eq!(TextureFormat::Nv12.plane_count(), 2);
        assert_eq!(TextureFormat::Yu12.plane_count(), 3);
        assert!(!TextureFormat::Rgba8Unorm.is_multi_planar());
    }

    #[test]
    fn bt709_limited_white_and_black() {
        let m = ColorInfo::BT709_LIMITED.yuv_to_rgb_matrix_4x4();
        let eval = |y: f32, cb: f32, cr: f32| -> [f32; 3] {
            [
                m[0] * y + m[4] * cb + m[8] * cr + m[12],
                m[1] * y + m[5] * cb + m[9] * cr + m[13],
                m[2] * y + m[6] * cb + m[10] * cr + m[14],
            ]
        };

        // Limited-range black: Y=16/255, Cb=128/255, Cr=128/255 -> (0, 0, 0)
        let black = eval(16.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0);
        for c in black {
            assert!(c.abs() < 1e-4, "expected 0.0, got {c}");
        }

        // Limited-range white: Y=235/255, Cb=128/255, Cr=128/255 -> (1, 1, 1)
        let white = eval(235.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0);
        for c in white {
            assert!((c - 1.0).abs() < 1e-4, "expected 1.0, got {c}");
        }
    }

    #[test]
    fn visible_rect_transforms() {
        let rect = VisibleRect::new(0, 0, 1920, 1080);
        let st = rect.sample_transform(1920, 1088);
        assert!((st[0] - 1.0).abs() < 1e-6);
        assert!((st[3] - (1080.0 / 1088.0)).abs() < 1e-6);
        assert_eq!(rect.load_transform(), [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    }
}
