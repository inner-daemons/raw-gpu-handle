//! # `raw-gpu-handle-d3d12`
//!
//! Direct3D 12 (via the `windows` crate) export and import integration for
//! [`raw_gpu_handle`].
//!
//! On Windows, this crate enables sharing committed `ID3D12Resource` buffers
//! and textures (`D3D12ResourceNt`), `ID3D12Heap` allocations (`D3D12HeapNt`),
//! and `ID3D12Fence` timeline primitives (`D3D12FenceNt`) with Vulkan (`ash`),
//! `wgpu` (DX12 or Vulkan backend), and CUDA via Windows NT handles.
//!
//! On non-Windows targets, the crate still compiles cleanly with its [`enum@Error`]
//! type so multi-platform workspaces do not require extra target-gating.

#![deny(missing_debug_implementations)]
#![warn(missing_docs)]

use raw_gpu_handle::{MemoryHandleKind, SyncHandleKind, TextureFormat};
use thiserror::Error;

pub use raw_gpu_handle;

// Select the `windows` crate release via exactly one `windows-0-XX` feature.
// Whichever is chosen is aliased to `windows` so the rest of the crate is
// version-agnostic.
#[cfg(all(windows, feature = "windows-0-58"))]
extern crate windows_0_58 as windows;
#[cfg(all(windows, feature = "windows-0-59"))]
extern crate windows_0_59 as windows;
#[cfg(all(windows, feature = "windows-0-60"))]
extern crate windows_0_60 as windows;
#[cfg(all(windows, feature = "windows-0-61"))]
extern crate windows_0_61 as windows;
#[cfg(all(windows, feature = "windows-0-62"))]
extern crate windows_0_62 as windows;
#[cfg(all(windows, feature = "windows-0-101"))]
extern crate windows_0_101 as windows;

#[cfg(all(windows, not(any(feature = "windows-0-58", feature = "windows-0-59", feature = "windows-0-60", feature = "windows-0-61", feature = "windows-0-62", feature = "windows-0-101"))))]
compile_error!(
    "raw-gpu-handle-d3d12: enable exactly one `windows-0-XX` feature to select the `windows` crate version"
);

#[cfg(all(windows, any(
    all(feature = "windows-0-58", feature = "windows-0-59"),
    all(feature = "windows-0-58", feature = "windows-0-60"),
    all(feature = "windows-0-58", feature = "windows-0-61"),
    all(feature = "windows-0-58", feature = "windows-0-62"),
    all(feature = "windows-0-58", feature = "windows-0-101"),
    all(feature = "windows-0-59", feature = "windows-0-60"),
    all(feature = "windows-0-59", feature = "windows-0-61"),
    all(feature = "windows-0-59", feature = "windows-0-62"),
    all(feature = "windows-0-59", feature = "windows-0-101"),
    all(feature = "windows-0-60", feature = "windows-0-61"),
    all(feature = "windows-0-60", feature = "windows-0-62"),
    all(feature = "windows-0-60", feature = "windows-0-101"),
    all(feature = "windows-0-61", feature = "windows-0-62"),
    all(feature = "windows-0-61", feature = "windows-0-101"),
    all(feature = "windows-0-62", feature = "windows-0-101")
)))]
compile_error!(
    "raw-gpu-handle-d3d12: multiple `windows-0-XX` features enabled; enable exactly one (a dependency may be forcing a different `windows` version than yours)"
);

/// Errors returned by Direct3D 12 external handle operations.
#[derive(Debug, Error)]
pub enum Error {
    /// Underlying Win32 / COM / Direct3D 12 error.
    #[cfg(windows)]
    #[error("Direct3D 12 / Win32 error: {0}")]
    Windows(#[from] windows::core::Error),

    /// Physical adapter LUID mismatch between exporter and importer.
    #[error("incompatible GPU adapter LUID for D3D12 handle import")]
    IncompatibleDevice,

    /// External memory handle kind is not supported by Direct3D 12.
    #[error("unsupported D3D12 external memory handle kind: {0:?}")]
    UnsupportedMemoryHandleKind(MemoryHandleKind),

    /// External sync handle kind is not supported by Direct3D 12.
    #[error("unsupported D3D12 external sync handle kind: {0:?}")]
    UnsupportedSyncHandleKind(SyncHandleKind),

    /// Texture format has no supported DXGI mapping.
    #[error("unsupported DXGI texture format: {0:?}")]
    UnsupportedFormat(TextureFormat),

    /// Handle value was null or `INVALID_HANDLE_VALUE`.
    #[error("invalid Win32 HANDLE")]
    InvalidHandle,

    /// Invalid descriptor parameter.
    #[error("invalid D3D12 resource descriptor: {0}")]
    InvalidDescriptor(&'static str),
}

#[cfg(windows)]
mod imp {
    use super::Error;
    use raw_gpu_handle::{
        BufferDescriptor, BufferUsage, DeviceId, HandleError, HasDeviceId, HasRawMemoryHandle,
        HasRawSyncHandle, MAX_PLANES, MemoryDescriptor, PlaneLayout, RawMemoryHandle,
        RawSyncHandle, SyncDescriptor, SyncKind, TextureDescriptor, TextureDimension,
        TextureFormat, TextureLayout, TextureTiling, TextureUsage, Win32Handle,
    };
    use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HANDLE};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_FENCE_FLAG_SHARED, D3D12_HEAP_FLAG_SHARED,
        D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_UNKNOWN,
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12Device, ID3D12Fence, ID3D12Heap, ID3D12Resource,
    };
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
        DXGI_FORMAT_NV12, DXGI_FORMAT_P010, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R16G16_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
    };
    use windows::Win32::Graphics::Dxgi::IDXGIAdapter1;

    /// Owns a Win32 NT `HANDLE` and closes it with `CloseHandle` on drop.
    #[derive(Debug)]
    pub struct OwnedWin32Handle(Win32Handle);

    impl OwnedWin32Handle {
        /// Wraps a raw Win32 `HANDLE`, verifying it is non-null and not
        /// `INVALID_HANDLE_VALUE`.
        pub fn from_handle(handle: HANDLE) -> Result<Self, Error> {
            let h = Win32Handle::from_ptr(handle.0).ok_or(Error::InvalidHandle)?;
            Ok(Self(h))
        }

        /// Returns the borrowed [`Win32Handle`].
        #[inline]
        pub fn as_win32_handle(&self) -> Win32Handle {
            self.0
        }
    }

    impl Drop for OwnedWin32Handle {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(HANDLE(self.0.as_ptr()));
            }
        }
    }

    /// Maps a [`TextureFormat`] to its [`DXGI_FORMAT`].
    pub fn format_to_dxgi(format: TextureFormat) -> Result<DXGI_FORMAT, Error> {
        match format {
            TextureFormat::R8Unorm => Ok(DXGI_FORMAT_R8_UNORM),
            TextureFormat::R16Unorm => Ok(DXGI_FORMAT_R16_UNORM),
            TextureFormat::Rg8Unorm => Ok(DXGI_FORMAT_R8G8_UNORM),
            TextureFormat::Rg16Unorm => Ok(DXGI_FORMAT_R16G16_UNORM),
            TextureFormat::Rgba8Unorm => Ok(DXGI_FORMAT_R8G8B8A8_UNORM),
            TextureFormat::Rgba8UnormSrgb => Ok(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB),
            TextureFormat::Bgra8Unorm => Ok(DXGI_FORMAT_B8G8R8A8_UNORM),
            TextureFormat::Bgra8UnormSrgb => Ok(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB),
            TextureFormat::Rgb10a2Unorm => Ok(DXGI_FORMAT_R10G10B10A2_UNORM),
            TextureFormat::Rgba16Float => Ok(DXGI_FORMAT_R16G16B16A16_FLOAT),
            TextureFormat::Rgba32Float => Ok(DXGI_FORMAT_R32G32B32A32_FLOAT),
            TextureFormat::Nv12 => Ok(DXGI_FORMAT_NV12),
            TextureFormat::P010 => Ok(DXGI_FORMAT_P010),
            other => Err(Error::UnsupportedFormat(other)),
        }
    }

    /// Queries the [`DeviceId`] (`LUID` + node mask `1`) from an [`ID3D12Device`].
    pub fn device_id(device: &ID3D12Device) -> DeviceId {
        let luid = unsafe { device.GetAdapterLuid() };
        DeviceId::from_luid(luid.LowPart, luid.HighPart, 1)
    }

    /// Queries the [`DeviceId`] (`LUID` + node mask `1`) from an [`IDXGIAdapter1`].
    pub fn adapter_device_id(adapter: &IDXGIAdapter1) -> Result<DeviceId, Error> {
        let desc = unsafe { adapter.GetDesc1() }?;
        Ok(DeviceId::from_luid(
            desc.AdapterLuid.LowPart,
            desc.AdapterLuid.HighPart,
            1,
        ))
    }

    fn default_heap_props() -> D3D12_HEAP_PROPERTIES {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
            MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
        }
    }

    fn buffer_usage_to_flags(usage: BufferUsage) -> D3D12_RESOURCE_FLAGS {
        let mut flags = D3D12_RESOURCE_FLAG_NONE;
        if usage.contains(BufferUsage::STORAGE) {
            flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        }
        flags
    }

    fn texture_usage_to_flags(usage: TextureUsage, format: TextureFormat) -> D3D12_RESOURCE_FLAGS {
        let mut flags = D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
        if usage.contains(TextureUsage::RENDER_ATTACHMENT) && !format.is_multi_planar() {
            flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        }
        if usage.contains(TextureUsage::STORAGE_BINDING) && !format.is_multi_planar() {
            flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        }
        flags
    }

    /// A shared D3D12 buffer paired with its exported NT handle and descriptor.
    #[derive(Debug)]
    pub struct ExportedD3d12Buffer {
        resource: ID3D12Resource,
        _handle: OwnedWin32Handle,
        descriptor: BufferDescriptor,
    }

    impl ExportedD3d12Buffer {
        /// Creates a committed shared D3D12 buffer (`D3D12_HEAP_FLAG_SHARED`)
        /// and exports a `D3D12ResourceNt` shared NT handle.
        pub fn new(device: &ID3D12Device, size: u64, usage: BufferUsage) -> Result<Self, Error> {
            if size == 0 {
                return Err(Error::InvalidDescriptor("buffer size must be non-zero"));
            }

            let heap_props = default_heap_props();
            let res_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Alignment: 0,
                Width: size,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: buffer_usage_to_flags(usage),
            };

            let mut resource: Option<ID3D12Resource> = None;
            unsafe {
                device.CreateCommittedResource(
                    &heap_props,
                    D3D12_HEAP_FLAG_SHARED,
                    &res_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut resource,
                )?;
            }
            let resource = resource.ok_or(Error::InvalidHandle)?;

            let alloc_info = unsafe { device.GetResourceAllocationInfo(0, &[res_desc]) };
            let raw_nt = unsafe {
                device.CreateSharedHandle(&resource, None, GENERIC_ALL.0, None)?
            };
            let handle = OwnedWin32Handle::from_handle(raw_nt)?;

            let descriptor = BufferDescriptor {
                memory: MemoryDescriptor {
                    handle: RawMemoryHandle::D3D12ResourceNt(handle.as_win32_handle()),
                    device_id: device_id(device),
                    allocation_size: alloc_info.SizeInBytes.max(size),
                    offset: 0,
                    size,
                    alignment: alloc_info.Alignment.max(1),
                    dedicated: true,
                },
                usage,
            };

            Ok(Self {
                resource,
                _handle: handle,
                descriptor,
            })
        }

        /// Returns a reference to the underlying [`ID3D12Resource`].
        #[inline]
        pub fn resource(&self) -> &ID3D12Resource {
            &self.resource
        }

        /// Returns the [`BufferDescriptor`] to pass to Vulkan (`ash`), `wgpu`,
        /// CUDA, or another D3D12 device.
        #[inline]
        pub fn descriptor(&self) -> BufferDescriptor {
            self.descriptor
        }
    }

    impl HasDeviceId for ExportedD3d12Buffer {
        fn device_id(&self) -> DeviceId {
            self.descriptor.memory.device_id
        }
    }

    impl HasRawMemoryHandle for ExportedD3d12Buffer {
        fn raw_memory_handle(&self) -> Result<RawMemoryHandle, HandleError> {
            Ok(self.descriptor.memory.handle)
        }
    }

    /// Imports a shared buffer into an [`ID3D12Device`].
    ///
    /// Supports `D3D12ResourceNt` (directly opened as `ID3D12Resource`) and
    /// `D3D12HeapNt` (opened as `ID3D12Heap` and placed at `desc.memory.offset`).
    ///
    /// # Safety
    /// `desc.memory.handle` must be a valid, live Win32 shared NT handle for a
    /// compatible D3D12 buffer or heap on the same adapter.
    pub unsafe fn import_buffer(
        device: &ID3D12Device,
        desc: &BufferDescriptor,
    ) -> Result<ID3D12Resource, Error> {
        let local_id = device_id(device);
        if !local_id.is_same_device(&desc.memory.device_id) {
            return Err(Error::IncompatibleDevice);
        }

        match desc.memory.handle {
            RawMemoryHandle::D3D12ResourceNt(h) => {
                let mut resource: Option<ID3D12Resource> = None;
                unsafe {
                    device.OpenSharedHandle(HANDLE(h.as_ptr()), &mut resource)?;
                }
                resource.ok_or(Error::InvalidHandle)
            }
            RawMemoryHandle::D3D12HeapNt(h) => {
                let mut heap: Option<ID3D12Heap> = None;
                unsafe {
                    device.OpenSharedHandle(HANDLE(h.as_ptr()), &mut heap)?;
                }
                let heap = heap.ok_or(Error::InvalidHandle)?;
                let res_desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Alignment: 0,
                    Width: desc.memory.size,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_UNKNOWN,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: buffer_usage_to_flags(desc.usage),
                };
                let mut resource: Option<ID3D12Resource> = None;
                unsafe {
                    device.CreatePlacedResource(
                        &heap,
                        desc.memory.offset,
                        &res_desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut resource,
                    )?;
                }
                resource.ok_or(Error::InvalidHandle)
            }
            other => Err(Error::UnsupportedMemoryHandleKind(other.kind())),
        }
    }

    /// A shared D3D12 texture paired with its exported NT handle and descriptor.
    #[derive(Debug)]
    pub struct ExportedD3d12Texture {
        resource: ID3D12Resource,
        _handle: OwnedWin32Handle,
        descriptor: TextureDescriptor,
    }

    impl ExportedD3d12Texture {
        /// Creates a committed shared D3D12 texture (`D3D12_HEAP_FLAG_SHARED` +
        /// `D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS`) and exports a
        /// `D3D12ResourceNt` shared NT handle.
        pub fn new(
            device: &ID3D12Device,
            width: u32,
            height: u32,
            depth_or_array_layers: u32,
            dimension: TextureDimension,
            format: TextureFormat,
            usage: TextureUsage,
        ) -> Result<Self, Error> {
            if width == 0 || height == 0 || depth_or_array_layers == 0 {
                return Err(Error::InvalidDescriptor(
                    "texture dimensions must be non-zero",
                ));
            }
            let dxgi_format = format_to_dxgi(format)?;
            let d3d_dim = match dimension {
                TextureDimension::D1 => D3D12_RESOURCE_DIMENSION_TEXTURE1D,
                TextureDimension::D2 => D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                TextureDimension::D3 => D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            };

            let heap_props = default_heap_props();
            let res_desc = D3D12_RESOURCE_DESC {
                Dimension: d3d_dim,
                Alignment: 0,
                Width: width as u64,
                Height: height,
                DepthOrArraySize: depth_or_array_layers as u16,
                MipLevels: 1,
                Format: dxgi_format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: texture_usage_to_flags(usage, format),
            };

            let mut resource: Option<ID3D12Resource> = None;
            unsafe {
                device.CreateCommittedResource(
                    &heap_props,
                    D3D12_HEAP_FLAG_SHARED,
                    &res_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut resource,
                )?;
            }
            let resource = resource.ok_or(Error::InvalidHandle)?;

            let alloc_info = unsafe { device.GetResourceAllocationInfo(0, &[res_desc]) };
            let raw_nt = unsafe {
                device.CreateSharedHandle(&resource, None, GENERIC_ALL.0, None)?
            };
            let handle = OwnedWin32Handle::from_handle(raw_nt)?;

            let descriptor = TextureDescriptor {
                memory: MemoryDescriptor {
                    handle: RawMemoryHandle::D3D12ResourceNt(handle.as_win32_handle()),
                    device_id: device_id(device),
                    allocation_size: alloc_info.SizeInBytes,
                    offset: 0,
                    size: alloc_info.SizeInBytes,
                    alignment: alloc_info.Alignment.max(1),
                    dedicated: true,
                },
                width,
                height,
                depth_or_array_layers,
                mip_level_count: 1,
                sample_count: 1,
                dimension,
                format,
                tiling: TextureTiling::Optimal,
                usage,
                layout: TextureLayout::General,
                plane_count: 0,
                planes: [PlaneLayout::default(); MAX_PLANES],
                color_info: None,
                visible_rect: None,
            };

            Ok(Self {
                resource,
                _handle: handle,
                descriptor,
            })
        }

        /// Returns a reference to the underlying [`ID3D12Resource`].
        #[inline]
        pub fn resource(&self) -> &ID3D12Resource {
            &self.resource
        }

        /// Returns the [`TextureDescriptor`] for sharing with another device or API.
        #[inline]
        pub fn descriptor(&self) -> TextureDescriptor {
            self.descriptor
        }
    }

    impl HasDeviceId for ExportedD3d12Texture {
        fn device_id(&self) -> DeviceId {
            self.descriptor.memory.device_id
        }
    }

    impl HasRawMemoryHandle for ExportedD3d12Texture {
        fn raw_memory_handle(&self) -> Result<RawMemoryHandle, HandleError> {
            Ok(self.descriptor.memory.handle)
        }
    }

    /// Imports a shared texture into an [`ID3D12Device`].
    ///
    /// # Safety
    /// `desc.memory.handle` must be a valid, live `D3D12ResourceNt` or
    /// `D3D11TextureNt` shared handle on the same adapter.
    pub unsafe fn import_texture(
        device: &ID3D12Device,
        desc: &TextureDescriptor,
    ) -> Result<ID3D12Resource, Error> {
        let local_id = device_id(device);
        if !local_id.is_same_device(&desc.memory.device_id) {
            return Err(Error::IncompatibleDevice);
        }

        match desc.memory.handle {
            RawMemoryHandle::D3D12ResourceNt(h) | RawMemoryHandle::D3D11TextureNt(h) => {
                let mut resource: Option<ID3D12Resource> = None;
                unsafe {
                    device.OpenSharedHandle(HANDLE(h.as_ptr()), &mut resource)?;
                }
                resource.ok_or(Error::InvalidHandle)
            }
            other => Err(Error::UnsupportedMemoryHandleKind(other.kind())),
        }
    }

    /// A shared D3D12 timeline fence paired with its exported NT handle and
    /// [`SyncDescriptor`].
    #[derive(Debug)]
    pub struct ExportedD3d12Fence {
        fence: ID3D12Fence,
        _handle: OwnedWin32Handle,
        descriptor: SyncDescriptor,
    }

    impl ExportedD3d12Fence {
        /// Creates a shared [`ID3D12Fence`] (`D3D12_FENCE_FLAG_SHARED`) and
        /// exports a `D3D12FenceNt` handle compatible with Vulkan timeline
        /// semaphores (`VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT`) and
        /// CUDA (`CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE`).
        pub fn new(device: &ID3D12Device, initial_value: u64) -> Result<Self, Error> {
            let fence: ID3D12Fence =
                unsafe { device.CreateFence(initial_value, D3D12_FENCE_FLAG_SHARED)? };
            let raw_nt = unsafe {
                device.CreateSharedHandle(&fence, None, GENERIC_ALL.0, None)?
            };
            let handle = OwnedWin32Handle::from_handle(raw_nt)?;
            let descriptor = SyncDescriptor::timeline(
                RawSyncHandle::D3D12FenceNt(handle.as_win32_handle()),
                device_id(device),
                initial_value,
            );
            Ok(Self {
                fence,
                _handle: handle,
                descriptor,
            })
        }

        /// Returns a reference to the underlying [`ID3D12Fence`].
        #[inline]
        pub fn fence(&self) -> &ID3D12Fence {
            &self.fence
        }

        /// Returns the [`SyncDescriptor`].
        #[inline]
        pub fn descriptor(&self) -> SyncDescriptor {
            self.descriptor
        }
    }

    impl HasDeviceId for ExportedD3d12Fence {
        fn device_id(&self) -> DeviceId {
            self.descriptor.device_id
        }
    }

    impl HasRawSyncHandle for ExportedD3d12Fence {
        fn raw_sync_handle(&self) -> Result<RawSyncHandle, HandleError> {
            Ok(self.descriptor.handle)
        }
    }

    /// Imports a shared `D3D12FenceNt` handle into an [`ID3D12Device`].
    ///
    /// # Safety
    /// `desc.handle` must be a valid, live `D3D12FenceNt` handle on the same adapter.
    pub unsafe fn import_fence(
        device: &ID3D12Device,
        desc: &SyncDescriptor,
    ) -> Result<ID3D12Fence, Error> {
        let local_id = device_id(device);
        if !local_id.is_same_device(&desc.device_id) {
            return Err(Error::IncompatibleDevice);
        }
        if !matches!(desc.kind, SyncKind::Timeline { .. }) {
            return Err(Error::InvalidDescriptor(
                "D3D12 fences only support timeline synchronization",
            ));
        }

        match desc.handle {
            RawSyncHandle::D3D12FenceNt(h) => {
                let mut fence: Option<ID3D12Fence> = None;
                unsafe {
                    device.OpenSharedHandle(HANDLE(h.as_ptr()), &mut fence)?;
                }
                fence.ok_or(Error::InvalidHandle)
            }
            other => Err(Error::UnsupportedSyncHandleKind(other.kind())),
        }
    }
}

#[cfg(windows)]
pub use imp::*;
