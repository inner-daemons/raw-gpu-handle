//! Physical device identification, external capability probing, and memory type
//! selection for Vulkan (`ash`).

use crate::{Error, conv};
use ash::vk;
use raw_gpu_handle::{DeviceId, MemoryHandleKind, SyncHandleKind, TextureFormat};
use std::ffi::CStr;

/// Summary of external interop and video extensions supported by a Vulkan
/// physical device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExternalCapabilities {
    /// Vulkan API version supported by the physical device.
    pub api_version: u32,
    /// `VK_KHR_external_memory_fd` (`OPAQUE_FD`).
    pub external_memory_fd: bool,
    /// `VK_EXT_external_memory_dma_buf` extension advertised.
    pub external_memory_dmabuf: bool,
    /// Driver reports `EXPORTABLE` support for `DMA_BUF_EXT` memory.
    pub external_memory_dmabuf_export: bool,
    /// Driver reports `IMPORTABLE` support for `DMA_BUF_EXT` memory.
    pub external_memory_dmabuf_import: bool,
    /// `VK_EXT_image_drm_format_modifier`.
    pub drm_format_modifier: bool,
    /// `VK_KHR_external_memory_win32` (`OPAQUE_WIN32`, `D3D12_RESOURCE`, `D3D12_HEAP`).
    pub external_memory_win32: bool,
    /// `VK_KHR_external_semaphore_fd` (`OPAQUE_FD`, `SYNC_FD`).
    pub external_semaphore_fd: bool,
    /// `VK_KHR_external_semaphore_win32` (`OPAQUE_WIN32`, `D3D12_FENCE`).
    pub external_semaphore_win32: bool,
    /// Timeline semaphores (core in Vulkan 1.2 or `VK_KHR_timeline_semaphore`).
    pub timeline_semaphore: bool,
    /// Multi-planar YCbCr formats / sampler YCbCr conversion (core in 1.1 or extension).
    pub sampler_ycbcr_conversion: bool,
    /// `VK_EXT_metal_objects` (MoltenVK / KosmicKrisp on Apple platforms).
    pub metal_objects: bool,
    /// `VK_KHR_video_queue` + `VK_KHR_video_decode_queue`.
    pub video_decode_queue: bool,
    /// `VK_KHR_video_decode_h264`.
    pub video_decode_h264: bool,
    /// `VK_KHR_video_decode_h265`.
    pub video_decode_h265: bool,
    /// `VK_KHR_video_decode_av1`.
    pub video_decode_av1: bool,
}

/// Export/import support flags queried from Vulkan for a specific resource
/// configuration and [`MemoryHandleKind`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExternalMemorySupport {
    /// Handle kind can be exported from Vulkan.
    pub exportable: bool,
    /// Handle kind can be imported into Vulkan.
    pub importable: bool,
    /// Driver requires `VK_KHR_dedicated_allocation` for this handle kind.
    pub dedicated_only: bool,
}

impl ExternalCapabilities {
    /// Queries a Vulkan physical device for its external interop capabilities.
    ///
    /// # Safety
    /// `instance` and `physical_device` must be valid Vulkan handles.
    pub unsafe fn query(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
    ) -> Result<Self, Error> {
        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        let exts = unsafe { instance.enumerate_device_extension_properties(physical_device) }?;

        let has_ext = |target: &CStr| -> bool {
            exts.iter().any(|e| {
                let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                name == target
            })
        };

        let api_version = props.api_version;
        let has_1_1 = api_version >= vk::API_VERSION_1_1;
        let has_1_2 = api_version >= vk::API_VERSION_1_2;

        let external_memory_fd = has_1_1 && has_ext(ash::khr::external_memory_fd::NAME);
        let external_memory_dmabuf =
            external_memory_fd && has_ext(ash::ext::external_memory_dma_buf::NAME);
        let drm_format_modifier = has_ext(ash::ext::image_drm_format_modifier::NAME);

        let (external_memory_dmabuf_export, external_memory_dmabuf_import) =
            if external_memory_dmabuf {
                let tiling = if drm_format_modifier {
                    raw_gpu_handle::TextureTiling::DrmModifier(raw_gpu_handle::DRM_FORMAT_MOD_LINEAR)
                } else {
                    raw_gpu_handle::TextureTiling::Linear
                };
                match unsafe {
                    query_external_image_support(
                        instance,
                        physical_device,
                        TextureFormat::Rgba8Unorm,
                        tiling,
                        raw_gpu_handle::TextureUsage::COPY_SRC
                            | raw_gpu_handle::TextureUsage::COPY_DST
                            | raw_gpu_handle::TextureUsage::TEXTURE_BINDING,
                        MemoryHandleKind::DmaBufFd,
                    )
                } {
                    Ok(sup) => (sup.exportable, sup.importable),
                    Err(_) => (false, false),
                }
            } else {
                (false, false)
            };

        let external_memory_win32 = has_1_1 && has_ext(ash::khr::external_memory_win32::NAME);
        let external_semaphore_fd = has_1_1 && has_ext(ash::khr::external_semaphore_fd::NAME);
        let external_semaphore_win32 = has_1_1 && has_ext(ash::khr::external_semaphore_win32::NAME);
        let timeline_semaphore = has_1_2 || has_ext(ash::khr::timeline_semaphore::NAME);
        let sampler_ycbcr_conversion =
            has_1_1 || has_ext(ash::khr::sampler_ycbcr_conversion::NAME);
        let metal_objects = has_ext(ash::ext::metal_objects::NAME);
        let video_decode_queue = has_ext(ash::khr::video_queue::NAME)
            && has_ext(ash::khr::video_decode_queue::NAME);
        let video_decode_h264 =
            video_decode_queue && has_ext(ash::khr::video_decode_h264::NAME);
        let video_decode_h265 =
            video_decode_queue && has_ext(ash::khr::video_decode_h265::NAME);
        let video_decode_av1 =
            video_decode_queue && has_ext(ash::khr::video_decode_av1::NAME);

        Ok(Self {
            api_version,
            external_memory_fd,
            external_memory_dmabuf,
            external_memory_dmabuf_export,
            external_memory_dmabuf_import,
            drm_format_modifier,
            external_memory_win32,
            external_semaphore_fd,
            external_semaphore_win32,
            timeline_semaphore,
            sampler_ycbcr_conversion,
            metal_objects,
            video_decode_queue,
            video_decode_h264,
            video_decode_h265,
            video_decode_av1,
        })
    }

    /// Returns `true` if any external memory sharing mechanism is supported.
    #[inline]
    pub const fn supports_external_memory(&self) -> bool {
        self.external_memory_fd || self.external_memory_win32 || self.metal_objects
    }

    /// Returns `true` if any external semaphore sharing mechanism is supported.
    #[inline]
    pub const fn supports_external_semaphore(&self) -> bool {
        self.external_semaphore_fd || self.external_semaphore_win32 || self.metal_objects
    }

    /// Returns the preferred platform memory handle kind for this physical device.
    pub const fn preferred_memory_handle_kind(&self) -> Option<MemoryHandleKind> {
        if self.external_memory_win32 {
            Some(MemoryHandleKind::Win32OpaqueNt)
        } else if self.external_memory_fd {
            Some(MemoryHandleKind::OpaqueFd)
        } else if self.metal_objects {
            Some(MemoryHandleKind::MetalTexture)
        } else {
            None
        }
    }

    /// Returns the preferred platform synchronization handle kind for this physical device.
    pub const fn preferred_sync_handle_kind(&self) -> Option<SyncHandleKind> {
        if self.external_semaphore_win32 {
            Some(SyncHandleKind::Win32OpaqueNt)
        } else if self.external_semaphore_fd {
            Some(SyncHandleKind::OpaqueFd)
        } else if self.metal_objects {
            Some(SyncHandleKind::MetalSharedEvent)
        } else {
            None
        }
    }

    /// Returns the list of supported external memory & synchronization device
    /// extensions to enable when creating a `vk::Device`.
    pub fn supported_external_extensions(&self) -> Vec<&'static CStr> {
        let mut exts = Vec::new();
        if self.external_memory_fd {
            exts.push(ash::khr::external_memory_fd::NAME);
        }
        if self.external_memory_dmabuf {
            exts.push(ash::ext::external_memory_dma_buf::NAME);
        }
        if self.drm_format_modifier {
            exts.push(ash::ext::image_drm_format_modifier::NAME);
        }
        if self.external_memory_win32 {
            exts.push(ash::khr::external_memory_win32::NAME);
        }
        if self.external_semaphore_fd {
            exts.push(ash::khr::external_semaphore_fd::NAME);
        }
        if self.external_semaphore_win32 {
            exts.push(ash::khr::external_semaphore_win32::NAME);
        }
        if self.timeline_semaphore && self.api_version < vk::API_VERSION_1_2 {
            exts.push(ash::khr::timeline_semaphore::NAME);
        }
        if self.metal_objects {
            exts.push(ash::ext::metal_objects::NAME);
        }
        exts
    }
}

/// Queries the [`DeviceId`] (`deviceUUID`, `driverUUID`, and Windows `LUID` if
/// valid) for a Vulkan physical device.
///
/// # Safety
/// `instance` and `physical_device` must be valid Vulkan handles. The instance
/// must be Vulkan 1.1+ (or have `VK_KHR_get_physical_device_properties2`
/// enabled).
pub unsafe fn device_id(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> DeviceId {
    let mut id_props = vk::PhysicalDeviceIDProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
    unsafe {
        instance.get_physical_device_properties2(physical_device, &mut props2);
    }

    let mut id = DeviceId::from_vulkan_uuids(id_props.device_uuid, id_props.driver_uuid);
    if id_props.device_luid_valid == vk::TRUE {
        id = id.with_luid(id_props.device_luid, id_props.device_node_mask);
    }
    id
}

/// Finds a Vulkan memory type index satisfying both `type_bits` and
/// `required_flags`.
///
/// # Safety
/// `instance` and `physical_device` must be valid Vulkan handles.
pub unsafe fn find_memory_type_index(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    type_bits: u32,
    required_flags: vk::MemoryPropertyFlags,
) -> Result<u32, Error> {
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    for (idx, ty) in mem_props.memory_types_as_slice().iter().enumerate() {
        if (type_bits & (1u32 << idx)) != 0 && ty.property_flags.contains(required_flags) {
            return Ok(idx as u32);
        }
    }
    Err(Error::NoSuitableMemoryType { type_bits })
}

/// Queries supported Linux DRM format modifiers for `format` on a physical
/// device (requires `VK_EXT_image_drm_format_modifier`).
///
/// # Safety
/// `instance` and `physical_device` must be valid Vulkan handles and the device
/// must support `VK_EXT_image_drm_format_modifier`.
pub unsafe fn query_drm_format_modifiers(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    format: TextureFormat,
) -> Result<Vec<vk::DrmFormatModifierPropertiesEXT>, Error> {
    let vk_format = conv::format_to_vk(format)?;

    let mut count_list = vk::DrmFormatModifierPropertiesListEXT::default();
    let mut format_props = vk::FormatProperties2::default().push_next(&mut count_list);
    unsafe {
        instance.get_physical_device_format_properties2(
            physical_device,
            vk_format,
            &mut format_props,
        );
    }

    let count = count_list.drm_format_modifier_count as usize;
    if count == 0 {
        return Ok(Vec::new());
    }

    let mut modifiers = vec![vk::DrmFormatModifierPropertiesEXT::default(); count];
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default()
        .drm_format_modifier_properties(&mut modifiers);
    let mut format_props = vk::FormatProperties2::default().push_next(&mut list);
    unsafe {
        instance.get_physical_device_format_properties2(
            physical_device,
            vk_format,
            &mut format_props,
        );
    }
    let actual_count = list.drm_format_modifier_count as usize;
    modifiers.truncate(actual_count);
    Ok(modifiers)
}

/// Queries whether a Vulkan physical device supports exporting and/or importing
/// an image with the given format, tiling, usage, and [`MemoryHandleKind`].
///
/// Uses `vkGetPhysicalDeviceImageFormatProperties2` with
/// `VkPhysicalDeviceExternalImageFormatInfo`.
///
/// # Safety
/// `instance` and `physical_device` must be valid Vulkan 1.1+ handles.
pub unsafe fn query_external_image_support(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    format: TextureFormat,
    tiling: raw_gpu_handle::TextureTiling,
    usage: raw_gpu_handle::TextureUsage,
    handle_kind: MemoryHandleKind,
) -> Result<ExternalMemorySupport, Error> {
    let vk_format = conv::format_to_vk(format)?;
    let vk_handle_type = conv::memory_handle_kind_to_vk(handle_kind)?;
    let vk_usage = conv::texture_usage_to_vk(usage);
    let mut flags = vk::ImageCreateFlags::empty();
    if format.is_multi_planar() {
        flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
    }

    let mut ext_info =
        vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(vk_handle_type);
    let mut drm_mod_info = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default();
    let vk_tiling = match tiling {
        raw_gpu_handle::TextureTiling::Optimal => vk::ImageTiling::OPTIMAL,
        raw_gpu_handle::TextureTiling::Linear => vk::ImageTiling::LINEAR,
        raw_gpu_handle::TextureTiling::DrmModifier(m) => {
            drm_mod_info = drm_mod_info
                .drm_format_modifier(m)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT
        }
        _ => vk::ImageTiling::OPTIMAL,
    };

    let mut fmt_info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(vk_format)
        .ty(vk::ImageType::TYPE_2D)
        .tiling(vk_tiling)
        .usage(vk_usage)
        .flags(flags)
        .push_next(&mut ext_info);
    if vk_tiling == vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT {
        fmt_info = fmt_info.push_next(&mut drm_mod_info);
    }

    let mut ext_props = vk::ExternalImageFormatProperties::default();
    let mut img_props = vk::ImageFormatProperties2::default().push_next(&mut ext_props);

    match unsafe {
        instance.get_physical_device_image_format_properties2(
            physical_device,
            &fmt_info,
            &mut img_props,
        )
    } {
        Ok(()) => {
            let f = ext_props.external_memory_properties.external_memory_features;
            Ok(ExternalMemorySupport {
                exportable: f.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE),
                importable: f.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE),
                dedicated_only: f.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY),
            })
        }
        Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => Ok(ExternalMemorySupport::default()),
        Err(e) => Err(e.into()),
    }
}

/// Queries whether a Vulkan physical device supports exporting and/or importing
/// a buffer with the given usage and [`MemoryHandleKind`].
///
/// # Safety
/// `instance` and `physical_device` must be valid Vulkan 1.1+ handles.
pub unsafe fn query_external_buffer_support(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    usage: raw_gpu_handle::BufferUsage,
    handle_kind: MemoryHandleKind,
) -> Result<ExternalMemorySupport, Error> {
    let vk_handle_type = conv::memory_handle_kind_to_vk(handle_kind)?;
    let info = vk::PhysicalDeviceExternalBufferInfo::default()
        .usage(conv::buffer_usage_to_vk(usage))
        .handle_type(vk_handle_type);
    let mut props = vk::ExternalBufferProperties::default();
    unsafe {
        instance.get_physical_device_external_buffer_properties(physical_device, &info, &mut props);
    }
    let f = props.external_memory_properties.external_memory_features;
    Ok(ExternalMemorySupport {
        exportable: f.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE),
        importable: f.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE),
        dedicated_only: f.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY),
    })
}
