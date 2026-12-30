//! Conversions between `raw-gpu-handle` descriptors and `wgpu` types.

use crate::Error;
use raw_gpu_handle::{
    BufferUsage, TextureDimension, TextureFormat, TextureLayout, TextureUsage, TransferFunction,
};

/// Maps [`TextureFormat`] to [`wgpu::TextureFormat`].
pub fn format_to_wgpu(format: TextureFormat) -> Result<wgpu::TextureFormat, Error> {
    match format {
        TextureFormat::R8Unorm => Ok(wgpu::TextureFormat::R8Unorm),
        TextureFormat::R16Unorm => Ok(wgpu::TextureFormat::R16Unorm),
        TextureFormat::Rg8Unorm => Ok(wgpu::TextureFormat::Rg8Unorm),
        TextureFormat::Rg16Unorm => Ok(wgpu::TextureFormat::Rg16Unorm),
        TextureFormat::Rgba8Unorm => Ok(wgpu::TextureFormat::Rgba8Unorm),
        TextureFormat::Rgba8UnormSrgb => Ok(wgpu::TextureFormat::Rgba8UnormSrgb),
        TextureFormat::Bgra8Unorm => Ok(wgpu::TextureFormat::Bgra8Unorm),
        TextureFormat::Bgra8UnormSrgb => Ok(wgpu::TextureFormat::Bgra8UnormSrgb),
        TextureFormat::Rgb10a2Unorm => Ok(wgpu::TextureFormat::Rgb10a2Unorm),
        TextureFormat::Rgba16Float => Ok(wgpu::TextureFormat::Rgba16Float),
        TextureFormat::Rgba32Float => Ok(wgpu::TextureFormat::Rgba32Float),
        TextureFormat::Nv12 => Ok(wgpu::TextureFormat::NV12),
        TextureFormat::P010 => Ok(wgpu::TextureFormat::P010),
        other => Err(Error::UnsupportedFormat(other)),
    }
}

/// Maps [`wgpu::TextureFormat`] to [`TextureFormat`].
pub fn wgpu_to_format(format: wgpu::TextureFormat) -> Result<TextureFormat, Error> {
    match format {
        wgpu::TextureFormat::R8Unorm => Ok(TextureFormat::R8Unorm),
        wgpu::TextureFormat::R16Unorm => Ok(TextureFormat::R16Unorm),
        wgpu::TextureFormat::Rg8Unorm => Ok(TextureFormat::Rg8Unorm),
        wgpu::TextureFormat::Rg16Unorm => Ok(TextureFormat::Rg16Unorm),
        wgpu::TextureFormat::Rgba8Unorm => Ok(TextureFormat::Rgba8Unorm),
        wgpu::TextureFormat::Rgba8UnormSrgb => Ok(TextureFormat::Rgba8UnormSrgb),
        wgpu::TextureFormat::Bgra8Unorm => Ok(TextureFormat::Bgra8Unorm),
        wgpu::TextureFormat::Bgra8UnormSrgb => Ok(TextureFormat::Bgra8UnormSrgb),
        wgpu::TextureFormat::Rgb10a2Unorm => Ok(TextureFormat::Rgb10a2Unorm),
        wgpu::TextureFormat::Rgba16Float => Ok(TextureFormat::Rgba16Float),
        wgpu::TextureFormat::Rgba32Float => Ok(TextureFormat::Rgba32Float),
        wgpu::TextureFormat::NV12 => Ok(TextureFormat::Nv12),
        wgpu::TextureFormat::P010 => Ok(TextureFormat::P010),
        other => Err(Error::UnsupportedWgpuFormat(other)),
    }
}

/// Maps [`wgpu::BufferUsages`] to [`BufferUsage`].
///
/// Note that `MAP_READ` and `MAP_WRITE` are rejected for external shared
/// buffers because cross-API external allocations cannot be mapped through `wgpu`.
pub fn wgpu_buffer_usages_to_raw(usage: wgpu::BufferUsages) -> Result<BufferUsage, Error> {
    if usage.intersects(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::MAP_WRITE) {
        return Err(Error::InvalidDescriptor(
            "externally shared wgpu buffers cannot have MAP_READ or MAP_WRITE usage",
        ));
    }
    let mut out = BufferUsage::EMPTY;
    if usage.contains(wgpu::BufferUsages::COPY_SRC) {
        out |= BufferUsage::COPY_SRC;
    }
    if usage.contains(wgpu::BufferUsages::COPY_DST) {
        out |= BufferUsage::COPY_DST;
    }
    if usage.contains(wgpu::BufferUsages::UNIFORM) {
        out |= BufferUsage::UNIFORM;
    }
    if usage.contains(wgpu::BufferUsages::STORAGE) {
        out |= BufferUsage::STORAGE;
    }
    if usage.contains(wgpu::BufferUsages::VERTEX) {
        out |= BufferUsage::VERTEX;
    }
    if usage.contains(wgpu::BufferUsages::INDEX) {
        out |= BufferUsage::INDEX;
    }
    if usage.contains(wgpu::BufferUsages::INDIRECT) {
        out |= BufferUsage::INDIRECT;
    }
    Ok(out)
}

/// Maps [`BufferUsage`] to [`wgpu::BufferUsages`].
pub fn raw_buffer_usage_to_wgpu(usage: BufferUsage) -> wgpu::BufferUsages {
    let mut out = wgpu::BufferUsages::empty();
    if usage.contains(BufferUsage::COPY_SRC) {
        out |= wgpu::BufferUsages::COPY_SRC;
    }
    if usage.contains(BufferUsage::COPY_DST) {
        out |= wgpu::BufferUsages::COPY_DST;
    }
    if usage.contains(BufferUsage::UNIFORM) {
        out |= wgpu::BufferUsages::UNIFORM;
    }
    if usage.contains(BufferUsage::STORAGE) {
        out |= wgpu::BufferUsages::STORAGE;
    }
    if usage.contains(BufferUsage::VERTEX) {
        out |= wgpu::BufferUsages::VERTEX;
    }
    if usage.contains(BufferUsage::INDEX) {
        out |= wgpu::BufferUsages::INDEX;
    }
    if usage.contains(BufferUsage::INDIRECT) {
        out |= wgpu::BufferUsages::INDIRECT;
    }
    out
}

/// Maps [`wgpu::TextureUsages`] to [`TextureUsage`].
pub fn wgpu_texture_usages_to_raw(usage: wgpu::TextureUsages) -> TextureUsage {
    let mut out = TextureUsage::EMPTY;
    if usage.contains(wgpu::TextureUsages::COPY_SRC) {
        out |= TextureUsage::COPY_SRC;
    }
    if usage.contains(wgpu::TextureUsages::COPY_DST) {
        out |= TextureUsage::COPY_DST;
    }
    if usage.contains(wgpu::TextureUsages::TEXTURE_BINDING) {
        out |= TextureUsage::TEXTURE_BINDING;
    }
    if usage.contains(wgpu::TextureUsages::STORAGE_BINDING) {
        out |= TextureUsage::STORAGE_BINDING;
    }
    if usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
        out |= TextureUsage::RENDER_ATTACHMENT;
    }
    out
}

/// Maps [`TextureUsage`] to [`wgpu::TextureUsages`].
pub fn raw_texture_usage_to_wgpu(usage: TextureUsage) -> wgpu::TextureUsages {
    let mut out = wgpu::TextureUsages::empty();
    if usage.contains(TextureUsage::COPY_SRC) {
        out |= wgpu::TextureUsages::COPY_SRC;
    }
    if usage.contains(TextureUsage::COPY_DST) {
        out |= wgpu::TextureUsages::COPY_DST;
    }
    if usage.contains(TextureUsage::TEXTURE_BINDING) {
        out |= wgpu::TextureUsages::TEXTURE_BINDING;
    }
    if usage.contains(TextureUsage::STORAGE_BINDING) {
        out |= wgpu::TextureUsages::STORAGE_BINDING;
    }
    if usage.contains(TextureUsage::RENDER_ATTACHMENT) {
        out |= wgpu::TextureUsages::RENDER_ATTACHMENT;
    }
    out
}

/// Maps [`wgpu::TextureUsages`] to [`wgpu::TextureUses`] for `wgpu-hal` descriptors.
pub fn texture_usages_to_hal_uses(usage: wgpu::TextureUsages) -> wgpu::TextureUses {
    let mut uses = wgpu::TextureUses::empty();
    if usage.contains(wgpu::TextureUsages::COPY_SRC) {
        uses |= wgpu::TextureUses::COPY_SRC;
    }
    if usage.contains(wgpu::TextureUsages::COPY_DST) {
        uses |= wgpu::TextureUses::COPY_DST;
    }
    if usage.contains(wgpu::TextureUsages::TEXTURE_BINDING) {
        uses |= wgpu::TextureUses::RESOURCE;
    }
    if usage.contains(wgpu::TextureUsages::STORAGE_BINDING) {
        uses |= wgpu::TextureUses::STORAGE_READ_WRITE;
    }
    if usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
        uses |= wgpu::TextureUses::COLOR_TARGET;
    }
    uses
}

/// Maps [`TextureLayout`] to the corresponding `wgpu::TextureUses` initial
/// state for `wgpu::Device::create_texture_from_hal` (so `wgpu` matches the
/// driver's real image layout without discarding pixel contents).
pub fn layout_to_initial_wgpu_uses(layout: TextureLayout) -> wgpu::TextureUses {
    match layout {
        TextureLayout::Undefined => wgpu::TextureUses::UNINITIALIZED,
        TextureLayout::General => wgpu::TextureUses::STORAGE_READ_WRITE,
        TextureLayout::ShaderReadOnly => wgpu::TextureUses::RESOURCE,
        TextureLayout::TransferSrc => wgpu::TextureUses::COPY_SRC,
        TextureLayout::TransferDst => wgpu::TextureUses::COPY_DST,
        TextureLayout::ColorAttachment => wgpu::TextureUses::COLOR_TARGET,
        TextureLayout::Present => wgpu::TextureUses::PRESENT,
        _ => wgpu::TextureUses::STORAGE_READ_WRITE,
    }
}

/// Maps [`TextureDimension`] to [`wgpu::TextureDimension`].
pub fn dimension_to_wgpu(dim: TextureDimension) -> wgpu::TextureDimension {
    match dim {
        TextureDimension::D1 => wgpu::TextureDimension::D1,
        TextureDimension::D2 => wgpu::TextureDimension::D2,
        TextureDimension::D3 => wgpu::TextureDimension::D3,
    }
}

/// Maps [`wgpu::TextureDimension`] to [`TextureDimension`].
pub fn wgpu_to_dimension(dim: wgpu::TextureDimension) -> TextureDimension {
    match dim {
        wgpu::TextureDimension::D1 => TextureDimension::D1,
        wgpu::TextureDimension::D2 => TextureDimension::D2,
        wgpu::TextureDimension::D3 => TextureDimension::D3,
    }
}

/// Maps a [`TransferFunction`] to [`wgpu::ExternalTextureTransferFunction`].
pub fn transfer_function_to_wgpu(tf: TransferFunction) -> wgpu::ExternalTextureTransferFunction {
    match tf {
        TransferFunction::Linear => wgpu::ExternalTextureTransferFunction::default(),
        TransferFunction::Srgb => wgpu::ExternalTextureTransferFunction {
            a: 1.055,
            b: 0.003_130_8,
            g: 2.4,
            k: 12.92,
        },
        TransferFunction::Bt709 => wgpu::ExternalTextureTransferFunction {
            a: 1.099,
            b: 0.018,
            g: 1.0 / 0.45,
            k: 4.5,
        },
        // PQ / HLG require dedicated tonemapping shaders beyond the piecewise power curve;
        // pass through identity so shaders can apply custom HDR curves if desired.
        _ => wgpu::ExternalTextureTransferFunction::default(),
    }
}
