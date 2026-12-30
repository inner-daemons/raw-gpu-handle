//! Exportable and imported `wgpu::Texture` interop (RGBA, DMA-BUF, and
//! multi-planar NV12/P010 video textures on Vulkan and Direct3D 12).

use crate::{Error, conv};
use raw_gpu_handle::{
    ColorInfo, DRM_FORMAT_MOD_INVALID, DeviceId, HandleError, HasDeviceId, HasRawMemoryHandle,
    MAX_PLANES, MemoryDescriptor, MemoryHandleKind, PlaneLayout, RawMemoryHandle,
    TextureDescriptor, TextureDimension, TextureLayout, TextureTiling, VisibleRect,
};
use raw_gpu_handle_ash::OwnedOsHandle;

#[derive(Debug)]
#[allow(dead_code)]
enum ExportHandleGuard {
    Vulkan(OwnedOsHandle),
    #[cfg(windows)]
    D3d12(raw_gpu_handle_d3d12::ExportedD3d12Texture),
}

/// A [`wgpu::Texture`] backed by exportable external GPU memory, together with
/// its [`TextureDescriptor`] and owning OS handle guard.
#[derive(Debug)]
pub struct ExportedTexture {
    texture: wgpu::Texture,
    _guard: ExportHandleGuard,
    descriptor: TextureDescriptor,
}

impl ExportedTexture {
    /// Returns a reference to the [`wgpu::Texture`].
    #[inline]
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// Updates the recorded handoff layout on the descriptor.
    #[inline]
    pub fn set_layout(&mut self, layout: TextureLayout) {
        self.descriptor.layout = layout;
    }

    /// Attaches optional color space metadata to the descriptor.
    #[inline]
    pub fn set_color_info(&mut self, color_info: ColorInfo) {
        self.descriptor.color_info = Some(color_info);
    }

    /// Attaches an optional visible crop rectangle to the descriptor.
    #[inline]
    pub fn set_visible_rect(&mut self, rect: VisibleRect) {
        self.descriptor.visible_rect = Some(rect);
    }

    /// Returns the [`TextureDescriptor`] to pass to another API or device.
    #[inline]
    pub fn descriptor(&self) -> TextureDescriptor {
        self.descriptor
    }
}

impl HasDeviceId for ExportedTexture {
    #[inline]
    fn device_id(&self) -> DeviceId {
        self.descriptor.memory.device_id
    }
}

impl HasRawMemoryHandle for ExportedTexture {
    #[inline]
    fn raw_memory_handle(&self) -> Result<RawMemoryHandle, HandleError> {
        Ok(self.descriptor.memory.handle)
    }
}

/// Creates a [`wgpu::Texture`] backed by exportable external memory and exports
/// its platform handle (supports `OpaqueFd`, `DmaBufFd` with linear or DRM
/// modifier tiling, `Win32OpaqueNt`, and `D3D12ResourceNt`).
pub fn create_exportable_texture(
    device: &wgpu::Device,
    desc: &wgpu::TextureDescriptor<'_>,
    tiling: TextureTiling,
    handle_kind: MemoryHandleKind,
) -> Result<ExportedTexture, Error> {
    if desc.size.width == 0 || desc.size.height == 0 || desc.size.depth_or_array_layers == 0 {
        return Err(Error::InvalidDescriptor(
            "texture dimensions must be non-zero",
        ));
    }

    let raw_format = conv::wgpu_to_format(desc.format)?;
    let raw_dim = conv::wgpu_to_dimension(desc.dimension);
    let raw_usage = conv::wgpu_texture_usages_to_raw(desc.usage);

    unsafe {
        if let Some(hal_dev) = device.as_hal::<wgpu::hal::vulkan::Api>() {
            return create_exportable_vulkan_texture(
                device,
                &hal_dev,
                desc,
                raw_format,
                raw_dim,
                raw_usage,
                tiling,
                handle_kind,
            );
        }

        #[cfg(windows)]
        if let Some(hal_dev) = device.as_hal::<wgpu::hal::dx12::Api>() {
            if handle_kind != MemoryHandleKind::D3D12ResourceNt {
                return Err(Error::UnsupportedMemoryHandleKind(handle_kind));
            }
            let exported = raw_gpu_handle_d3d12::ExportedD3d12Texture::new(
                hal_dev.raw_device(),
                desc.size.width,
                desc.size.height,
                desc.size.depth_or_array_layers,
                raw_dim,
                raw_format,
                raw_usage,
            )?;
            let tex_desc = exported.descriptor();
            let hal_tex = wgpu::hal::dx12::Device::texture_from_raw(
                exported.resource().clone(),
                desc.format,
                desc.dimension,
                desc.size,
                desc.mip_level_count,
                desc.sample_count,
                None,
            );
            let wgpu_tex = device.create_texture_from_hal::<wgpu::hal::dx12::Api>(
                hal_tex,
                desc,
                wgpu::TextureUses::UNINITIALIZED,
                false,
            );
            return Ok(ExportedTexture {
                texture: wgpu_tex,
                _guard: ExportHandleGuard::D3d12(exported),
                descriptor: tex_desc,
            });
        }
    }

    Err(Error::UnsupportedBackend)
}

#[allow(clippy::too_many_arguments)]
unsafe fn create_exportable_vulkan_texture(
    device: &wgpu::Device,
    hal_dev: &wgpu::hal::vulkan::Device,
    desc: &wgpu::TextureDescriptor<'_>,
    raw_format: raw_gpu_handle::TextureFormat,
    raw_dim: TextureDimension,
    raw_usage: raw_gpu_handle::TextureUsage,
    tiling: TextureTiling,
    handle_kind: MemoryHandleKind,
) -> Result<ExportedTexture, Error> {
    use ash::vk;

    let instance = hal_dev.shared_instance().raw_instance();
    let phys = hal_dev.raw_physical_device();
    let vk_dev = hal_dev.raw_device();

    let vk_format = raw_gpu_handle_ash::conv::format_to_vk(raw_format)?;
    let vk_handle_type = raw_gpu_handle_ash::conv::memory_handle_kind_to_vk(handle_kind)?;

    let mut create_flags = vk::ImageCreateFlags::empty();
    if raw_format.is_multi_planar() || !desc.view_formats.is_empty() {
        create_flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
    }
    if raw_format.is_multi_planar() {
        create_flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
    }

    let (vk_tiling, drm_mod_list_val) = match tiling {
        TextureTiling::Optimal => (vk::ImageTiling::OPTIMAL, None),
        TextureTiling::Linear => (vk::ImageTiling::LINEAR, None),
        TextureTiling::DrmModifier(m) => {
            if m == DRM_FORMAT_MOD_INVALID {
                (vk::ImageTiling::OPTIMAL, None)
            } else {
                (vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT, Some([m]))
            }
        }
        _ => (vk::ImageTiling::OPTIMAL, None),
    };

    let (extent, array_layers) = match raw_dim {
        TextureDimension::D3 => (
            vk::Extent3D {
                width: desc.size.width,
                height: desc.size.height,
                depth: desc.size.depth_or_array_layers,
            },
            1,
        ),
        TextureDimension::D1 | TextureDimension::D2 => (
            vk::Extent3D {
                width: desc.size.width,
                height: desc.size.height,
                depth: 1,
            },
            desc.size.depth_or_array_layers,
        ),
    };

    let mut ext_img_info =
        vk::ExternalMemoryImageCreateInfo::default().handle_types(vk_handle_type);
    let mut mod_list_info = vk::ImageDrmFormatModifierListCreateInfoEXT::default();

    let mut img_info = vk::ImageCreateInfo::default()
        .flags(create_flags)
        .image_type(raw_gpu_handle_ash::conv::texture_dimension_to_vk(raw_dim))
        .format(vk_format)
        .extent(extent)
        .mip_levels(desc.mip_level_count.max(1))
        .array_layers(array_layers)
        .samples(vk::SampleCountFlags::from_raw(desc.sample_count.max(1)))
        .tiling(vk_tiling)
        .usage(raw_gpu_handle_ash::conv::texture_usage_to_vk(raw_usage))
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .push_next(&mut ext_img_info);

    if let Some(ref mods) = drm_mod_list_val {
        mod_list_info = mod_list_info.drm_format_modifiers(mods);
        img_info = img_info.push_next(&mut mod_list_info);
    }

    let vk_img = unsafe { vk_dev.create_image(&img_info, None) }
        .map_err(raw_gpu_handle_ash::Error::from)?;
    let reqs = unsafe { vk_dev.get_image_memory_requirements(vk_img) };

    let memory_type_index = match unsafe {
        raw_gpu_handle_ash::find_memory_type_index(
            instance,
            phys,
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .or_else(|_| {
            raw_gpu_handle_ash::find_memory_type_index(
                instance,
                phys,
                reqs.memory_type_bits,
                vk::MemoryPropertyFlags::empty(),
            )
        })
    } {
        Ok(i) => i,
        Err(e) => {
            unsafe { vk_dev.destroy_image(vk_img, None) };
            return Err(e.into());
        }
    };

    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(vk_img);
    let mut export_alloc = vk::ExportMemoryAllocateInfo::default().handle_types(vk_handle_type);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size)
        .memory_type_index(memory_type_index)
        .push_next(&mut dedicated)
        .push_next(&mut export_alloc);

    let vk_mem = match unsafe { vk_dev.allocate_memory(&alloc_info, None) } {
        Ok(m) => m,
        Err(e) => {
            unsafe { vk_dev.destroy_image(vk_img, None) };
            return Err(raw_gpu_handle_ash::Error::from(e).into());
        }
    };

    if let Err(e) = unsafe { vk_dev.bind_image_memory(vk_img, vk_mem, 0) } {
        unsafe {
            vk_dev.free_memory(vk_mem, None);
            vk_dev.destroy_image(vk_img, None);
        }
        return Err(raw_gpu_handle_ash::Error::from(e).into());
    }

    let (os_handle, raw_handle) = match unsafe {
        raw_gpu_handle_ash::memory::export_memory_handle(instance, vk_dev, vk_mem, handle_kind)
    } {
        Ok(pair) => pair,
        Err(e) => {
            unsafe {
                vk_dev.free_memory(vk_mem, None);
                vk_dev.destroy_image(vk_img, None);
            }
            return Err(e.into());
        }
    };

    let mut planes = [PlaneLayout::default(); MAX_PLANES];
    let mut plane_count = 0u8;
    let mut actual_tiling = tiling;

    if vk_tiling == vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT {
        let drm_ext = ash::ext::image_drm_format_modifier::Device::new(instance, vk_dev);
        let mut mod_props = vk::ImageDrmFormatModifierPropertiesEXT::default();
        if unsafe { drm_ext.get_image_drm_format_modifier_properties(vk_img, &mut mod_props) }
            .is_ok()
        {
            actual_tiling = TextureTiling::DrmModifier(mod_props.drm_format_modifier);
        }
        plane_count = raw_format.plane_count();
        for p in 0..plane_count {
            let sub = vk::ImageSubresource {
                aspect_mask: raw_gpu_handle_ash::conv::plane_aspect_flag(raw_format, p),
                mip_level: 0,
                array_layer: 0,
            };
            let layout = unsafe { vk_dev.get_image_subresource_layout(vk_img, sub) };
            planes[p as usize] = PlaneLayout {
                offset: layout.offset,
                row_pitch: layout.row_pitch,
                array_pitch: layout.array_pitch,
                depth_pitch: layout.depth_pitch,
                size: layout.size,
                handle: None,
            };
        }
    } else if vk_tiling == vk::ImageTiling::LINEAR {
        plane_count = raw_format.plane_count();
        for p in 0..plane_count {
            let sub = vk::ImageSubresource {
                aspect_mask: raw_gpu_handle_ash::conv::multi_planar_aspect_flag(raw_format, p),
                mip_level: 0,
                array_layer: 0,
            };
            let layout = unsafe { vk_dev.get_image_subresource_layout(vk_img, sub) };
            planes[p as usize] = PlaneLayout {
                offset: layout.offset,
                row_pitch: layout.row_pitch,
                array_pitch: layout.array_pitch,
                depth_pitch: layout.depth_pitch,
                size: layout.size,
                handle: None,
            };
        }
    }

    let hal_desc = wgpu::hal::TextureDescriptor {
        label: desc.label,
        size: desc.size,
        mip_level_count: desc.mip_level_count,
        sample_count: desc.sample_count,
        dimension: desc.dimension,
        format: desc.format,
        usage: conv::texture_usages_to_hal_uses(desc.usage),
        memory_flags: wgpu::hal::MemoryFlags::empty(),
        texture_binding_view_dimension: None,
        view_formats: desc.view_formats.to_vec(),
    };
    let hal_tex = unsafe {
        hal_dev.texture_from_raw(
            vk_img,
            &hal_desc,
            None,
            wgpu::hal::vulkan::TextureMemory::Dedicated(vk_mem),
        )
    };
    let wgpu_tex = unsafe {
        device.create_texture_from_hal::<wgpu::hal::vulkan::Api>(
            hal_tex,
            desc,
            wgpu::TextureUses::UNINITIALIZED,
            false,
        )
    };

    let dev_id = unsafe { raw_gpu_handle_ash::device_id(instance, phys) };
    let tex_desc = TextureDescriptor {
        memory: MemoryDescriptor {
            handle: raw_handle,
            device_id: dev_id,
            allocation_size: reqs.size,
            offset: 0,
            size: reqs.size,
            alignment: reqs.alignment,
            dedicated: true,
        },
        width: desc.size.width,
        height: desc.size.height,
        depth_or_array_layers: desc.size.depth_or_array_layers,
        mip_level_count: desc.mip_level_count,
        sample_count: desc.sample_count,
        dimension: raw_dim,
        format: raw_format,
        tiling: actual_tiling,
        usage: raw_usage,
        layout: TextureLayout::Undefined,
        plane_count,
        planes,
        color_info: None,
        visible_rect: None,
    };

    Ok(ExportedTexture {
        texture: wgpu_tex,
        _guard: ExportHandleGuard::Vulkan(os_handle),
        descriptor: tex_desc,
    })
}

/// Imports a shared texture described by `desc` into a [`wgpu::Device`].
///
/// Supports single-plane color formats (`Rgba8Unorm`, `Bgra8Unorm`,
/// `Rgba16Float`, etc.), Linux DMA-BUF textures, and multi-planar video formats
/// (`Nv12`, `P010` — ensure `wgpu::Features::TEXTURE_FORMAT_NV12` or
/// `TEXTURE_FORMAT_P010` is enabled on `device`).
///
/// The texture's initial `wgpu` tracking state is derived from `desc.layout`,
/// and `cleared` is set to `true` whenever `desc.layout != TextureLayout::Undefined`
/// so existing pixel data produced by another API (e.g. `ash` video decode) is
/// preserved without an `UNDEFINED` discard transition.
///
/// # Safety
/// - `desc` must reference a live, compatible external texture allocation.
/// - `desc.layout` must accurately match the driver-side image layout at the
///   moment of import.
/// - The caller must ensure GPU execution ordering via external synchronization.
pub unsafe fn import_texture(
    device: &wgpu::Device,
    desc: &TextureDescriptor,
    usage: wgpu::TextureUsages,
    label: Option<&str>,
) -> Result<wgpu::Texture, Error> {
    let wgpu_format = conv::format_to_wgpu(desc.format)?;
    if wgpu_format == wgpu::TextureFormat::NV12
        && !device.features().contains(wgpu::Features::TEXTURE_FORMAT_NV12)
    {
        return Err(Error::MissingFeature("TEXTURE_FORMAT_NV12"));
    }
    if wgpu_format == wgpu::TextureFormat::P010
        && !device.features().contains(wgpu::Features::TEXTURE_FORMAT_P010)
    {
        return Err(Error::MissingFeature("TEXTURE_FORMAT_P010"));
    }

    let size = wgpu::Extent3d {
        width: desc.width,
        height: desc.height,
        depth_or_array_layers: desc.depth_or_array_layers,
    };
    let wgpu_dim = conv::dimension_to_wgpu(desc.dimension);
    let wgpu_desc = wgpu::TextureDescriptor {
        label,
        size,
        mip_level_count: desc.mip_level_count.max(1),
        sample_count: desc.sample_count.max(1),
        dimension: wgpu_dim,
        format: wgpu_format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    };
    let initial_uses = conv::layout_to_initial_wgpu_uses(desc.layout);
    let cleared = desc.layout != TextureLayout::Undefined;
    let raw_usage = conv::wgpu_texture_usages_to_raw(usage);

    unsafe {
        if let Some(hal_dev) = device.as_hal::<wgpu::hal::vulkan::Api>() {
            let instance = hal_dev.shared_instance().raw_instance();
            let phys = hal_dev.raw_physical_device();
            let vk_dev = hal_dev.raw_device();

            let imported = raw_gpu_handle_ash::ImportedTexture::import(
                instance,
                phys,
                vk_dev,
                desc,
                Some(raw_usage),
            )?;
            let (vk_img, vk_mem) = imported.into_raw();

            let hal_desc = wgpu::hal::TextureDescriptor {
                label,
                size,
                mip_level_count: desc.mip_level_count.max(1),
                sample_count: desc.sample_count.max(1),
                dimension: wgpu_dim,
                format: wgpu_format,
                usage: conv::texture_usages_to_hal_uses(usage),
                memory_flags: wgpu::hal::MemoryFlags::empty(),
                texture_binding_view_dimension: None,
                view_formats: Vec::new(),
            };
            let hal_tex = hal_dev.texture_from_raw(
                vk_img,
                &hal_desc,
                None,
                wgpu::hal::vulkan::TextureMemory::Dedicated(vk_mem),
            );
            return Ok(device.create_texture_from_hal::<wgpu::hal::vulkan::Api>(
                hal_tex,
                &wgpu_desc,
                initial_uses,
                cleared,
            ));
        }

        #[cfg(windows)]
        if let Some(hal_dev) = device.as_hal::<wgpu::hal::dx12::Api>() {
            let resource = raw_gpu_handle_d3d12::import_texture(hal_dev.raw_device(), desc)?;
            let hal_tex = wgpu::hal::dx12::Device::texture_from_raw(
                resource,
                wgpu_format,
                wgpu_dim,
                size,
                desc.mip_level_count.max(1),
                desc.sample_count.max(1),
                None,
            );
            return Ok(device.create_texture_from_hal::<wgpu::hal::dx12::Api>(
                hal_tex,
                &wgpu_desc,
                initial_uses,
                cleared,
            ));
        }
    }

    Err(Error::UnsupportedBackend)
}
