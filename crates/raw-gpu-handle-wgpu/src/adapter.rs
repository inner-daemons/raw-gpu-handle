//! Adapter capability probing, device identity queries, and interop-enabled
//! `wgpu::Device` creation.

use crate::Error;
use raw_gpu_handle::{DeviceId, MemoryHandleKind, SyncHandleKind};
use raw_gpu_handle_ash::ExternalCapabilities;

/// Summary of external GPU resource interop capabilities for a [`wgpu::Adapter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdapterCapabilities {
    /// Active `wgpu::Backend` for this adapter.
    pub backend: wgpu::Backend,
    /// Physical device & driver identity, if available on this backend.
    pub device_id: Option<DeviceId>,
    /// Detailed Vulkan external extension capabilities (when `backend == Vulkan`).
    pub vulkan: Option<ExternalCapabilities>,
    /// Whether this adapter supports `wgpu::Features::TEXTURE_FORMAT_NV12`.
    pub supports_nv12: bool,
    /// Whether this adapter supports `wgpu::Features::TEXTURE_FORMAT_P010`.
    pub supports_p010: bool,
    /// Whether this adapter supports `wgpu::Features::EXTERNAL_TEXTURE`.
    pub supports_external_texture: bool,
}

impl AdapterCapabilities {
    /// Returns `true` if the adapter supports sharing external GPU memory
    /// (buffers / textures).
    pub fn supports_external_memory(&self) -> bool {
        match self.backend {
            wgpu::Backend::Vulkan => self
                .vulkan
                .is_some_and(|v| v.supports_external_memory()),
            #[cfg(windows)]
            wgpu::Backend::Dx12 => true,
            _ => false,
        }
    }

    /// Returns `true` if the adapter advertises Linux DMA-BUF memory support
    /// (import or export).
    pub fn supports_dmabuf(&self) -> bool {
        self.vulkan.is_some_and(|v| v.external_memory_dmabuf)
    }

    /// Returns `true` if the adapter reports Vulkan `EXPORTABLE` support for
    /// Linux DMA-BUF images.
    pub fn supports_dmabuf_export(&self) -> bool {
        self.vulkan.is_some_and(|v| v.external_memory_dmabuf_export)
    }

    /// Returns `true` if the adapter reports Vulkan `IMPORTABLE` support for
    /// Linux DMA-BUF images.
    pub fn supports_dmabuf_import(&self) -> bool {
        self.vulkan.is_some_and(|v| v.external_memory_dmabuf_import)
    }

    /// Returns `true` if the adapter supports external semaphore / fence sharing.
    pub fn supports_external_semaphore(&self) -> bool {
        match self.backend {
            wgpu::Backend::Vulkan => self
                .vulkan
                .is_some_and(|v| v.supports_external_semaphore()),
            #[cfg(windows)]
            wgpu::Backend::Dx12 => true,
            _ => false,
        }
    }

    /// Returns the preferred external memory handle kind for this adapter.
    pub fn preferred_memory_handle_kind(&self) -> Option<MemoryHandleKind> {
        match self.backend {
            wgpu::Backend::Vulkan => self.vulkan?.preferred_memory_handle_kind(),
            #[cfg(windows)]
            wgpu::Backend::Dx12 => Some(MemoryHandleKind::D3D12ResourceNt),
            _ => None,
        }
    }

    /// Returns the preferred external synchronization handle kind for this adapter.
    pub fn preferred_sync_handle_kind(&self) -> Option<SyncHandleKind> {
        match self.backend {
            wgpu::Backend::Vulkan => self.vulkan?.preferred_sync_handle_kind(),
            #[cfg(windows)]
            wgpu::Backend::Dx12 => Some(SyncHandleKind::D3D12FenceNt),
            _ => None,
        }
    }
}

/// Inspects a [`wgpu::Adapter`] and returns its external interop capabilities.
pub fn adapter_capabilities(adapter: &wgpu::Adapter) -> AdapterCapabilities {
    let backend = adapter.get_info().backend;
    let features = adapter.features();
    let supports_nv12 = features.contains(wgpu::Features::TEXTURE_FORMAT_NV12);
    let supports_p010 = features.contains(wgpu::Features::TEXTURE_FORMAT_P010);
    let supports_external_texture = features.contains(wgpu::Features::EXTERNAL_TEXTURE);

    match backend {
        wgpu::Backend::Vulkan => unsafe {
            if let Some(hal_adapter) = adapter.as_hal::<wgpu::hal::vulkan::Api>() {
                let raw_instance = hal_adapter.shared_instance().raw_instance();
                let raw_phys = hal_adapter.raw_physical_device();
                let dev_id = raw_gpu_handle_ash::device_id(raw_instance, raw_phys);
                let vk_caps = ExternalCapabilities::query(raw_instance, raw_phys).ok();
                AdapterCapabilities {
                    backend,
                    device_id: Some(dev_id),
                    vulkan: vk_caps,
                    supports_nv12,
                    supports_p010,
                    supports_external_texture,
                }
            } else {
                AdapterCapabilities {
                    backend,
                    device_id: None,
                    vulkan: None,
                    supports_nv12,
                    supports_p010,
                    supports_external_texture,
                }
            }
        },
        #[cfg(windows)]
        wgpu::Backend::Dx12 => unsafe {
            let dev_id = adapter
                .as_hal::<wgpu::hal::dx12::Api>()
                .and_then(|hal_adapter| {
                    let desc = hal_adapter.raw_adapter().GetDesc1().ok()?;
                    Some(DeviceId::from_luid(
                        desc.AdapterLuid.LowPart,
                        desc.AdapterLuid.HighPart,
                        1,
                    ))
                });
            AdapterCapabilities {
                backend,
                device_id: dev_id,
                vulkan: None,
                supports_nv12,
                supports_p010,
                supports_external_texture,
            }
        },
        _ => AdapterCapabilities {
            backend,
            device_id: None,
            vulkan: None,
            supports_nv12,
            supports_p010,
            supports_external_texture,
        },
    }
}

/// Returns the [`DeviceId`] of a [`wgpu::Adapter`], if supported by its backend.
pub fn adapter_device_id(adapter: &wgpu::Adapter) -> Option<DeviceId> {
    adapter_capabilities(adapter).device_id
}

/// Returns the [`DeviceId`] of an already-created [`wgpu::Device`].
pub fn device_id(device: &wgpu::Device) -> Option<DeviceId> {
    unsafe {
        if let Some(hal_dev) = device.as_hal::<wgpu::hal::vulkan::Api>() {
            let raw_instance = hal_dev.shared_instance().raw_instance();
            let raw_phys = hal_dev.raw_physical_device();
            return Some(raw_gpu_handle_ash::device_id(raw_instance, raw_phys));
        }
        #[cfg(windows)]
        if let Some(hal_dev) = device.as_hal::<wgpu::hal::dx12::Api>() {
            return Some(raw_gpu_handle_d3d12::device_id(hal_dev.raw_device()));
        }
    }
    None
}

/// Creates a [`wgpu::Device`] and [`wgpu::Queue`] with all supported external
/// memory and synchronization extensions enabled.
///
/// On Vulkan, stock `wgpu::Adapter::request_device` enables external memory
/// extensions (including DMA-BUF and Win32) when available, but does **not**
/// enable `VK_KHR_external_semaphore_fd`. This helper opens the Vulkan HAL
/// device via `open_with_callback` so external semaphores are also enabled
/// whenever the driver supports them.
///
/// On Direct3D 12, standard shared handles require no extra device extensions
/// and this delegates directly to `adapter.request_device`.
pub fn create_device(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Result<(wgpu::Device, wgpu::Queue), Error> {
    match adapter.get_info().backend {
        wgpu::Backend::Vulkan => unsafe {
            let hal_adapter = adapter
                .as_hal::<wgpu::hal::vulkan::Api>()
                .ok_or(Error::UnsupportedBackend)?;
            let raw_instance = hal_adapter.shared_instance().raw_instance();
            let raw_phys = hal_adapter.raw_physical_device();
            let vk_caps = ExternalCapabilities::query(raw_instance, raw_phys)?;
            let extra_exts = vk_caps.supported_external_extensions();

            let open_device = hal_adapter.open_with_callback(
                desc.required_features,
                &desc.required_limits,
                &desc.memory_hints,
                Some(Box::new(move |args| {
                    for ext in &extra_exts {
                        if !args.extensions.contains(ext) {
                            args.extensions.push(ext);
                        }
                    }
                })),
            )?;

            Ok(adapter.create_device_from_hal::<wgpu::hal::vulkan::Api>(open_device, desc)?)
        },
        #[cfg(windows)]
        wgpu::Backend::Dx12 => Ok(pollster::block_on(adapter.request_device(desc))?),
        _ => Err(Error::UnsupportedBackend),
    }
}
