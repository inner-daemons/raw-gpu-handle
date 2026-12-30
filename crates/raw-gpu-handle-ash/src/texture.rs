//! Exportable and imported Vulkan (`ash`) textures (RGBA, DMA-BUF, and
//! multi-planar video formats like NV12 / P010 / YU12), plus layout &
//! queue-family transfer helpers.

use crate::os_handle::OwnedOsHandle;
use crate::{Error, conv, device, memory};
use ash::vk;
use raw_gpu_handle::{
    ColorInfo, DRM_FORMAT_MOD_INVALID, DeviceId, HandleError, HasDeviceId, HasRawMemoryHandle,
    MAX_PLANES, MemoryDescriptor, MemoryHandleKind, PlaneLayout, RawMemoryHandle,
    TextureDescriptor, TextureDimension, TextureFormat, TextureLayout, TextureTiling, TextureUsage,
    VisibleRect,
};

/// Parameters for creating an exportable Vulkan texture.
#[derive(Clone, Copy, Debug)]
pub struct TextureCreateParams {
    /// Coded width in texels.
    pub width: u32,
    /// Coded height in texels.
    pub height: u32,
    /// Depth (3D) or array layer count (`1` for standard 2D).
    pub depth_or_array_layers: u32,
    /// Number of mip levels (default `1`).
    pub mip_level_count: u32,
    /// MSAA sample count (default `1`).
    pub sample_count: u32,
    /// Texture dimension (default `D2`).
    pub dimension: TextureDimension,
    /// Pixel format (including multi-planar `Nv12`, `P010`, `Yu12`).
    pub format: TextureFormat,
    /// Tiling or explicit DRM format modifier.
    pub tiling: TextureTiling,
    /// Intended image usage flags.
    pub usage: TextureUsage,
    /// Optional color space metadata (for video / `ExternalTexture`).
    pub color_info: Option<ColorInfo>,
    /// Optional visible crop rectangle (for macroblock-padded video).
    pub visible_rect: Option<VisibleRect>,
}

impl TextureCreateParams {
    /// Creates standard 2D texture parameters (`1` mip, `1` sample, `1` layer).
    pub const fn new_2d(
        width: u32,
        height: u32,
        format: TextureFormat,
        usage: TextureUsage,
    ) -> Self {
        Self {
            width,
            height,
            depth_or_array_layers: 1,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            tiling: TextureTiling::Optimal,
            usage,
            color_info: None,
            visible_rect: None,
        }
    }

    /// Sets the tiling / DRM format modifier mode.
    #[inline]
    pub const fn with_tiling(mut self, tiling: TextureTiling) -> Self {
        self.tiling = tiling;
        self
    }

    /// Sets color space metadata.
    #[inline]
    pub const fn with_color_info(mut self, color_info: ColorInfo) -> Self {
        self.color_info = Some(color_info);
        self
    }

    /// Sets the visible crop rectangle.
    #[inline]
    pub const fn with_visible_rect(mut self, rect: VisibleRect) -> Self {
        self.visible_rect = Some(rect);
        self
    }
}

/// A Vulkan image allocated with exportable dedicated external memory.
pub struct ExportedTexture {
    device: ash::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    _os_handle: OwnedOsHandle,
    descriptor: TextureDescriptor,
}

impl std::fmt::Debug for ExportedTexture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExportedTexture")
            .field("image", &self.image)
            .field("memory", &self.memory)
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl ExportedTexture {
    /// Creates an exportable `vk::Image` backed by dedicated external memory
    /// and exports its platform handle.
    ///
    /// # Safety
    /// - `instance`, `physical_device`, and `device` must be valid Vulkan handles.
    /// - Extensions required for `handle_kind` and `params.tiling` (e.g.,
    ///   `VK_EXT_image_drm_format_modifier` for [`TextureTiling::DrmModifier`])
    ///   must be enabled on `device`.
    pub unsafe fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        params: &TextureCreateParams,
        handle_kind: MemoryHandleKind,
    ) -> Result<Self, Error> {
        if params.width == 0 || params.height == 0 || params.depth_or_array_layers == 0 {
            return Err(Error::InvalidDescriptor("texture dimensions must be non-zero"));
        }

        let vk_format = conv::format_to_vk(params.format)?;
        let vk_handle_type = conv::memory_handle_kind_to_vk(handle_kind)?;
        let mut create_flags = vk::ImageCreateFlags::empty();
        if params.format.is_multi_planar() {
            create_flags |=
                vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        }

        let (vk_tiling, drm_mod_list_val) = match params.tiling {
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

        let mut ext_img_info =
            vk::ExternalMemoryImageCreateInfo::default().handle_types(vk_handle_type);
        let mut mod_list_info = vk::ImageDrmFormatModifierListCreateInfoEXT::default();

        let (extent, array_layers) = match params.dimension {
            TextureDimension::D3 => (
                vk::Extent3D {
                    width: params.width,
                    height: params.height,
                    depth: params.depth_or_array_layers,
                },
                1,
            ),
            TextureDimension::D1 | TextureDimension::D2 => (
                vk::Extent3D {
                    width: params.width,
                    height: params.height,
                    depth: 1,
                },
                params.depth_or_array_layers,
            ),
        };

        let mut img_info = vk::ImageCreateInfo::default()
            .flags(create_flags)
            .image_type(conv::texture_dimension_to_vk(params.dimension))
            .format(vk_format)
            .extent(extent)
            .mip_levels(params.mip_level_count.max(1))
            .array_layers(array_layers)
            .samples(vk::SampleCountFlags::from_raw(params.sample_count.max(1)))
            .tiling(vk_tiling)
            .usage(conv::texture_usage_to_vk(params.usage))
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext_img_info);

        if let Some(ref mods) = drm_mod_list_val {
            mod_list_info = mod_list_info.drm_format_modifiers(mods);
            img_info = img_info.push_next(&mut mod_list_info);
        }

        let image = unsafe { device.create_image(&img_info, None) }?;
        let reqs = unsafe { device.get_image_memory_requirements(image) };

        let memory_type_index = match unsafe {
            device::find_memory_type_index(
                instance,
                physical_device,
                reqs.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .or_else(|_| {
                device::find_memory_type_index(
                    instance,
                    physical_device,
                    reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::empty(),
                )
            })
        } {
            Ok(idx) => idx,
            Err(e) => {
                unsafe { device.destroy_image(image, None) };
                return Err(e);
            }
        };

        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let mut export_info = vk::ExportMemoryAllocateInfo::default().handle_types(vk_handle_type);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(memory_type_index)
            .push_next(&mut dedicated_info)
            .push_next(&mut export_info);

        let vk_mem = match unsafe { device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { device.destroy_image(image, None) };
                return Err(e.into());
            }
        };

        if let Err(e) = unsafe { device.bind_image_memory(image, vk_mem, 0) } {
            unsafe {
                device.free_memory(vk_mem, None);
                device.destroy_image(image, None);
            }
            return Err(e.into());
        }

        let (os_handle, raw_handle) =
            match unsafe { memory::export_memory_handle(instance, device, vk_mem, handle_kind) } {
                Ok(pair) => pair,
                Err(e) => {
                    unsafe {
                        device.free_memory(vk_mem, None);
                        device.destroy_image(image, None);
                    }
                    return Err(e);
                }
            };

        // Query actual per-plane subresource layouts for Linear or DRM-modifier images.
        let mut planes = [PlaneLayout::default(); MAX_PLANES];
        let mut plane_count = 0u8;
        let mut actual_tiling = params.tiling;

        if vk_tiling == vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT {
            let drm_ext = ash::ext::image_drm_format_modifier::Device::new(instance, device);
            let mut mod_props = vk::ImageDrmFormatModifierPropertiesEXT::default();
            if unsafe { drm_ext.get_image_drm_format_modifier_properties(image, &mut mod_props) }
                .is_ok()
            {
                actual_tiling = TextureTiling::DrmModifier(mod_props.drm_format_modifier);
            }
            plane_count = params.format.plane_count();
            for p in 0..plane_count {
                let sub = vk::ImageSubresource {
                    aspect_mask: conv::plane_aspect_flag(params.format, p),
                    mip_level: 0,
                    array_layer: 0,
                };
                let layout = unsafe { device.get_image_subresource_layout(image, sub) };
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
            plane_count = params.format.plane_count();
            for p in 0..plane_count {
                let sub = vk::ImageSubresource {
                    aspect_mask: conv::multi_planar_aspect_flag(params.format, p),
                    mip_level: 0,
                    array_layer: 0,
                };
                let layout = unsafe { device.get_image_subresource_layout(image, sub) };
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

        let dev_id = unsafe { device::device_id(instance, physical_device) };
        let descriptor = TextureDescriptor {
            memory: MemoryDescriptor {
                handle: raw_handle,
                device_id: dev_id,
                allocation_size: reqs.size,
                offset: 0,
                size: reqs.size,
                alignment: reqs.alignment,
                dedicated: true,
            },
            width: params.width,
            height: params.height,
            depth_or_array_layers: params.depth_or_array_layers,
            mip_level_count: params.mip_level_count.max(1),
            sample_count: params.sample_count.max(1),
            dimension: params.dimension,
            format: params.format,
            tiling: actual_tiling,
            usage: params.usage,
            layout: TextureLayout::Undefined,
            plane_count,
            planes,
            color_info: params.color_info,
            visible_rect: params.visible_rect,
        };

        Ok(Self {
            device: device.clone(),
            image,
            memory: vk_mem,
            _os_handle: os_handle,
            descriptor,
        })
    }

    /// Returns the underlying `vk::Image`.
    #[inline]
    pub fn image(&self) -> vk::Image {
        self.image
    }

    /// Returns the underlying `vk::DeviceMemory`.
    #[inline]
    pub fn memory(&self) -> vk::DeviceMemory {
        self.memory
    }

    /// Updates the recorded handoff layout on the descriptor (call after
    /// transitioning the image to e.g. [`TextureLayout::General`] or
    /// [`TextureLayout::ShaderReadOnly`] before passing [`descriptor`](Self::descriptor)
    /// to an importer).
    #[inline]
    pub fn set_layout(&mut self, layout: TextureLayout) {
        self.descriptor.layout = layout;
    }

    /// Returns the [`TextureDescriptor`] for sharing with another device or API.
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

impl Drop for ExportedTexture {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_image(self.image, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

/// A Vulkan image imported from a [`TextureDescriptor`].
pub struct ImportedTexture {
    device: ash::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    descriptor: TextureDescriptor,
    owned: bool,
}

impl std::fmt::Debug for ImportedTexture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImportedTexture")
            .field("image", &self.image)
            .field("memory", &self.memory)
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl ImportedTexture {
    /// Imports a shared texture from `desc` into `device`.
    ///
    /// Supports `OPAQUE_FD`, `DMA_BUF_EXT` (with explicit DRM format modifiers
    /// or linear/optimal fallback), `OPAQUE_WIN32`, `D3D12_RESOURCE`, and
    /// multi-planar video formats (`Nv12`, `P010`, `Yu12`).
    ///
    /// # Safety
    /// - `instance`, `physical_device`, and `device` must be valid Vulkan handles.
    /// - `desc` must reference a live, compatible external image allocation.
    pub unsafe fn import(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        desc: &TextureDescriptor,
        usage_override: Option<TextureUsage>,
    ) -> Result<Self, Error> {
        if desc.width == 0 || desc.height == 0 || desc.depth_or_array_layers == 0 {
            return Err(Error::InvalidDescriptor("texture dimensions must be non-zero"));
        }
        if desc.is_disjoint() {
            return Err(Error::DisjointPlanesUnsupported);
        }

        let usage = usage_override.unwrap_or(desc.usage);
        let vk_format = conv::format_to_vk(desc.format)?;
        let vk_handle_type = conv::memory_handle_kind_to_vk(desc.memory.handle.kind())?;

        let mut create_flags = vk::ImageCreateFlags::empty();
        if desc.format.is_multi_planar() {
            create_flags |=
                vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        }

        let mut subresource_layouts = [vk::SubresourceLayout::default(); MAX_PLANES];
        let mut drm_explicit_info = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default();
        let mut has_drm_explicit = false;

        let vk_tiling = match desc.tiling {
            TextureTiling::Optimal => vk::ImageTiling::OPTIMAL,
            TextureTiling::Linear => vk::ImageTiling::LINEAR,
            TextureTiling::DrmModifier(modifier) => {
                if modifier == DRM_FORMAT_MOD_INVALID {
                    vk::ImageTiling::OPTIMAL
                } else {
                    let active = desc.plane_layouts();
                    if active.is_empty() {
                        return Err(Error::InvalidDescriptor(
                            "DRM modifier texture requires at least one plane layout",
                        ));
                    }
                    for (dst, src) in subresource_layouts.iter_mut().zip(active.iter()) {
                        *dst = vk::SubresourceLayout {
                            offset: src.offset,
                            size: 0, // Must be 0 per Vulkan spec for explicit DRM modifier import
                            row_pitch: src.row_pitch,
                            array_pitch: src.array_pitch,
                            depth_pitch: src.depth_pitch,
                        };
                    }
                    drm_explicit_info = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
                        .drm_format_modifier(modifier)
                        .plane_layouts(&subresource_layouts[..active.len()]);
                    has_drm_explicit = true;
                    vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT
                }
            }
            _ => vk::ImageTiling::OPTIMAL,
        };

        let (extent, array_layers) = match desc.dimension {
            TextureDimension::D3 => (
                vk::Extent3D {
                    width: desc.width,
                    height: desc.height,
                    depth: desc.depth_or_array_layers,
                },
                1,
            ),
            TextureDimension::D1 | TextureDimension::D2 => (
                vk::Extent3D {
                    width: desc.width,
                    height: desc.height,
                    depth: 1,
                },
                desc.depth_or_array_layers,
            ),
        };

        let mut ext_img_info =
            vk::ExternalMemoryImageCreateInfo::default().handle_types(vk_handle_type);
        let mut img_info = vk::ImageCreateInfo::default()
            .flags(create_flags)
            .image_type(conv::texture_dimension_to_vk(desc.dimension))
            .format(vk_format)
            .extent(extent)
            .mip_levels(desc.mip_level_count.max(1))
            .array_layers(array_layers)
            .samples(vk::SampleCountFlags::from_raw(desc.sample_count.max(1)))
            .tiling(vk_tiling)
            .usage(conv::texture_usage_to_vk(usage))
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext_img_info);

        if has_drm_explicit {
            img_info = img_info.push_next(&mut drm_explicit_info);
        }

        let image = unsafe { device.create_image(&img_info, None) }?;
        let reqs = unsafe { device.get_image_memory_requirements(image) };

        let vk_mem = match unsafe {
            memory::import_memory(
                instance,
                physical_device,
                device,
                &desc.memory,
                &reqs,
                None,
                Some(image),
            )
        } {
            Ok(m) => m,
            Err(e) => {
                unsafe { device.destroy_image(image, None) };
                return Err(e);
            }
        };

        if let Err(e) = unsafe { device.bind_image_memory(image, vk_mem, desc.memory.offset) } {
            unsafe {
                device.free_memory(vk_mem, None);
                device.destroy_image(image, None);
            }
            return Err(e.into());
        }

        Ok(Self {
            device: device.clone(),
            image,
            memory: vk_mem,
            descriptor: *desc,
            owned: true,
        })
    }

    /// Returns the imported `vk::Image`.
    #[inline]
    pub fn image(&self) -> vk::Image {
        self.image
    }

    /// Returns the imported `vk::DeviceMemory`.
    #[inline]
    pub fn memory(&self) -> vk::DeviceMemory {
        self.memory
    }

    /// Returns the descriptor this texture was imported from.
    #[inline]
    pub fn descriptor(&self) -> TextureDescriptor {
        self.descriptor
    }

    /// Consumes this wrapper and returns `(vk::Image, vk::DeviceMemory)`
    /// without destroying them (caller assumes ownership).
    #[inline]
    pub fn into_raw(mut self) -> (vk::Image, vk::DeviceMemory) {
        self.owned = false;
        (self.image, self.memory)
    }
}

impl Drop for ImportedTexture {
    fn drop(&mut self) {
        if self.owned {
            unsafe {
                self.device.destroy_image(self.image, None);
                self.device.free_memory(self.memory, None);
            }
        }
    }
}

/// Records an image layout and optional queue-family ownership transition
/// barrier (e.g. releasing to `vk::QUEUE_FAMILY_EXTERNAL` or transitioning to
/// `SHADER_READ_ONLY_OPTIMAL` / `GENERAL` before handoff to `wgpu`).
///
/// # Safety
/// `device`, `cmd`, and `image` must be valid Vulkan handles, and `cmd` must be
/// in the recording state.
#[allow(clippy::too_many_arguments)]
pub unsafe fn cmd_transition_image(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    src_queue_family: u32,
    dst_queue_family: u32,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .src_queue_family_index(src_queue_family)
        .dst_queue_family_index(dst_queue_family)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });

    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}
