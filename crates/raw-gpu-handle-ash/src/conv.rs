//! Type conversions between `raw-gpu-handle` descriptors and `ash::vk` types.

use crate::Error;
use ash::vk;
use raw_gpu_handle::{
    BufferUsage, MemoryHandleKind, SyncHandleKind, TextureDimension, TextureFormat, TextureLayout,
    TextureUsage,
};

/// Maps a [`TextureFormat`] to its Vulkan [`vk::Format`].
pub fn format_to_vk(format: TextureFormat) -> Result<vk::Format, Error> {
    match format {
        TextureFormat::R8Unorm => Ok(vk::Format::R8_UNORM),
        TextureFormat::R16Unorm => Ok(vk::Format::R16_UNORM),
        TextureFormat::Rg8Unorm => Ok(vk::Format::R8G8_UNORM),
        TextureFormat::Rg16Unorm => Ok(vk::Format::R16G16_UNORM),
        TextureFormat::Rgba8Unorm => Ok(vk::Format::R8G8B8A8_UNORM),
        TextureFormat::Rgba8UnormSrgb => Ok(vk::Format::R8G8B8A8_SRGB),
        TextureFormat::Bgra8Unorm => Ok(vk::Format::B8G8R8A8_UNORM),
        TextureFormat::Bgra8UnormSrgb => Ok(vk::Format::B8G8R8A8_SRGB),
        TextureFormat::Rgb10a2Unorm => Ok(vk::Format::A2B10G10R10_UNORM_PACK32),
        TextureFormat::Rgba16Float => Ok(vk::Format::R16G16B16A16_SFLOAT),
        TextureFormat::Rgba32Float => Ok(vk::Format::R32G32B32A32_SFLOAT),
        TextureFormat::Nv12 => Ok(vk::Format::G8_B8R8_2PLANE_420_UNORM),
        TextureFormat::P010 => Ok(vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16),
        TextureFormat::Yu12 => Ok(vk::Format::G8_B8_R8_3PLANE_420_UNORM),
        other => Err(Error::UnsupportedFormat(other)),
    }
}

/// Maps a Vulkan [`vk::Format`] back to [`TextureFormat`], if known.
pub fn vk_to_format(format: vk::Format) -> Option<TextureFormat> {
    match format {
        vk::Format::R8_UNORM => Some(TextureFormat::R8Unorm),
        vk::Format::R16_UNORM => Some(TextureFormat::R16Unorm),
        vk::Format::R8G8_UNORM => Some(TextureFormat::Rg8Unorm),
        vk::Format::R16G16_UNORM => Some(TextureFormat::Rg16Unorm),
        vk::Format::R8G8B8A8_UNORM => Some(TextureFormat::Rgba8Unorm),
        vk::Format::R8G8B8A8_SRGB => Some(TextureFormat::Rgba8UnormSrgb),
        vk::Format::B8G8R8A8_UNORM => Some(TextureFormat::Bgra8Unorm),
        vk::Format::B8G8R8A8_SRGB => Some(TextureFormat::Bgra8UnormSrgb),
        vk::Format::A2B10G10R10_UNORM_PACK32 => Some(TextureFormat::Rgb10a2Unorm),
        vk::Format::R16G16B16A16_SFLOAT => Some(TextureFormat::Rgba16Float),
        vk::Format::R32G32B32A32_SFLOAT => Some(TextureFormat::Rgba32Float),
        vk::Format::G8_B8R8_2PLANE_420_UNORM => Some(TextureFormat::Nv12),
        vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 => Some(TextureFormat::P010),
        vk::Format::G8_B8_R8_3PLANE_420_UNORM => Some(TextureFormat::Yu12),
        _ => None,
    }
}

/// Maps [`BufferUsage`] to [`vk::BufferUsageFlags`].
pub fn buffer_usage_to_vk(usage: BufferUsage) -> vk::BufferUsageFlags {
    let mut flags = vk::BufferUsageFlags::empty();
    if usage.contains(BufferUsage::COPY_SRC) {
        flags |= vk::BufferUsageFlags::TRANSFER_SRC;
    }
    if usage.contains(BufferUsage::COPY_DST) {
        flags |= vk::BufferUsageFlags::TRANSFER_DST;
    }
    if usage.contains(BufferUsage::UNIFORM) {
        flags |= vk::BufferUsageFlags::UNIFORM_BUFFER;
    }
    if usage.contains(BufferUsage::STORAGE) {
        flags |= vk::BufferUsageFlags::STORAGE_BUFFER;
    }
    if usage.contains(BufferUsage::VERTEX) {
        flags |= vk::BufferUsageFlags::VERTEX_BUFFER;
    }
    if usage.contains(BufferUsage::INDEX) {
        flags |= vk::BufferUsageFlags::INDEX_BUFFER;
    }
    if usage.contains(BufferUsage::INDIRECT) {
        flags |= vk::BufferUsageFlags::INDIRECT_BUFFER;
    }
    flags
}

/// Maps [`TextureUsage`] to [`vk::ImageUsageFlags`].
pub fn texture_usage_to_vk(usage: TextureUsage) -> vk::ImageUsageFlags {
    let mut flags = vk::ImageUsageFlags::empty();
    if usage.contains(TextureUsage::COPY_SRC) {
        flags |= vk::ImageUsageFlags::TRANSFER_SRC;
    }
    if usage.contains(TextureUsage::COPY_DST) {
        flags |= vk::ImageUsageFlags::TRANSFER_DST;
    }
    if usage.contains(TextureUsage::TEXTURE_BINDING) {
        flags |= vk::ImageUsageFlags::SAMPLED;
    }
    if usage.contains(TextureUsage::STORAGE_BINDING) {
        flags |= vk::ImageUsageFlags::STORAGE;
    }
    if usage.contains(TextureUsage::RENDER_ATTACHMENT) {
        flags |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if usage.contains(TextureUsage::VIDEO_DECODE_DST) {
        flags |= vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR;
    }
    flags
}

/// Maps [`TextureDimension`] to [`vk::ImageType`].
pub fn texture_dimension_to_vk(dim: TextureDimension) -> vk::ImageType {
    match dim {
        TextureDimension::D1 => vk::ImageType::TYPE_1D,
        TextureDimension::D2 => vk::ImageType::TYPE_2D,
        TextureDimension::D3 => vk::ImageType::TYPE_3D,
    }
}

/// Maps [`TextureLayout`] to [`vk::ImageLayout`].
pub fn texture_layout_to_vk(layout: TextureLayout) -> vk::ImageLayout {
    match layout {
        TextureLayout::Undefined => vk::ImageLayout::UNDEFINED,
        TextureLayout::General => vk::ImageLayout::GENERAL,
        TextureLayout::ShaderReadOnly => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        TextureLayout::TransferSrc => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        TextureLayout::TransferDst => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        TextureLayout::ColorAttachment => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        TextureLayout::Present => vk::ImageLayout::PRESENT_SRC_KHR,
        _ => vk::ImageLayout::GENERAL,
    }
}

/// Maps [`MemoryHandleKind`] to [`vk::ExternalMemoryHandleTypeFlags`].
pub fn memory_handle_kind_to_vk(
    kind: MemoryHandleKind,
) -> Result<vk::ExternalMemoryHandleTypeFlags, Error> {
    match kind {
        MemoryHandleKind::OpaqueFd => Ok(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD),
        MemoryHandleKind::DmaBufFd => Ok(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT),
        MemoryHandleKind::Win32OpaqueNt => Ok(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32),
        MemoryHandleKind::Win32OpaqueKmt => Ok(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32_KMT),
        MemoryHandleKind::D3D12ResourceNt => Ok(vk::ExternalMemoryHandleTypeFlags::D3D12_RESOURCE),
        MemoryHandleKind::D3D12HeapNt => Ok(vk::ExternalMemoryHandleTypeFlags::D3D12_HEAP),
        MemoryHandleKind::D3D11TextureNt => Ok(vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE),
        other => Err(Error::UnsupportedMemoryHandleKind(other)),
    }
}

/// Maps [`SyncHandleKind`] to [`vk::ExternalSemaphoreHandleTypeFlags`].
pub fn sync_handle_kind_to_vk(
    kind: SyncHandleKind,
) -> Result<vk::ExternalSemaphoreHandleTypeFlags, Error> {
    match kind {
        SyncHandleKind::OpaqueFd => Ok(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD),
        SyncHandleKind::SyncFd => Ok(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD),
        SyncHandleKind::Win32OpaqueNt => Ok(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32),
        SyncHandleKind::D3D12FenceNt => Ok(vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE),
        other => Err(Error::UnsupportedSyncHandleKind(other)),
    }
}

/// Returns the Vulkan aspect flag for plane `plane_index` of `format` (used for
/// `vkGetImageSubresourceLayout` and per-plane `VkImageView` creation).
pub fn plane_aspect_flag(format: TextureFormat, plane_index: u8) -> vk::ImageAspectFlags {
    if !format.is_multi_planar() {
        return vk::ImageAspectFlags::COLOR;
    }
    match plane_index {
        0 => vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
        1 => vk::ImageAspectFlags::MEMORY_PLANE_1_EXT,
        2 => vk::ImageAspectFlags::MEMORY_PLANE_2_EXT,
        _ => vk::ImageAspectFlags::MEMORY_PLANE_3_EXT,
    }
}

/// Returns the standard Vulkan multi-planar aspect (`PLANE_0` / `PLANE_1` / `PLANE_2`)
/// for non-DRM-modifier multi-planar images.
pub fn multi_planar_aspect_flag(format: TextureFormat, plane_index: u8) -> vk::ImageAspectFlags {
    if !format.is_multi_planar() {
        return vk::ImageAspectFlags::COLOR;
    }
    match plane_index {
        0 => vk::ImageAspectFlags::PLANE_0,
        1 => vk::ImageAspectFlags::PLANE_1,
        _ => vk::ImageAspectFlags::PLANE_2,
    }
}
