//! Local ownership transfer. Metal objects carry their own descriptors.
use super::Device;
use foreign_types::{ForeignType, ForeignTypeRef};
use objc2::rc::Retained;
use raw_gpu_handle::{External, Import};
use wgpu::hal::metal::{Api, Device as Hal};

#[derive(Debug, thiserror::Error)]
pub enum MetalError {
    #[error("expected the Metal device that created this object")]
    Device,
    #[error(
        "expected a single-level, single-sample, shader-readable RGBA8Unorm 2D texture within device limits"
    )]
    Texture,
    #[error("expected a nonempty four-byte aligned buffer within device limits")]
    Buffer,
}

impl Device<'_> {
    fn check_metal(&self, origin: &metal::DeviceRef) -> Result<(), MetalError> {
        let hal = unsafe { self.0.as_hal::<Api>() }.ok_or(MetalError::Device)?;
        let device = Retained::as_ptr(hal.raw_device());
        if device.cast::<()>() != origin.as_ptr().cast::<()>() {
            return Err(MetalError::Device);
        }
        Ok(())
    }
}

impl Import<(), metal::Texture> for Device<'_> {
    type Resource = wgpu::Texture;
    type Error = MetalError;
    /// # Safety
    /// Transfer an idle, fully initialized, non-memoryless texture with
    /// exclusive access to all backing storage, including any views or heap
    /// aliases. Do not reuse the allocation until wgpu releases it.
    unsafe fn import(
        &self,
        external: External<(), metal::Texture>,
    ) -> Result<wgpu::Texture, MetalError> {
        let t = external.handle;
        self.check_metal(t.device())?;
        let limit = self.0.limits().max_texture_dimension_2d as metal::NSUInteger;
        if t.texture_type() != metal::MTLTextureType::D2
            || t.pixel_format() != metal::MTLPixelFormat::RGBA8Unorm
            || t.mipmap_level_count() != 1
            || t.sample_count() != 1
            || t.array_length() != 1
            || !t.usage().contains(metal::MTLTextureUsage::ShaderRead)
            || !(1..=limit).contains(&t.width())
            || !(1..=limit).contains(&t.height())
        {
            return Err(MetalError::Texture);
        }
        let size = wgpu::Extent3d {
            width: t.width() as u32,
            height: t.height() as u32,
            depth_or_array_layers: 1,
        };
        let desc = wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            texture_binding_view_dimension: None,
            view_formats: &[],
        };
        // Ownership moves into the HAL object. No raw pointer outlives it.
        unsafe {
            let native = Hal::texture_from_raw(
                // Transfer the existing +1 Objective-C reference to objc2.
                Retained::from_raw(t.into_ptr().cast()).expect("owned MTLTexture"),
                desc.format,
                objc2_metal::MTLTextureType::Type2D,
                1,
                1,
                size.into(),
                None,
            );
            Ok(self.0.create_texture_from_hal::<Api>(
                native,
                &desc,
                wgpu::TextureUses::COPY_SRC,
                true,
            ))
        }
    }
}

impl Import<(), metal::Buffer> for Device<'_> {
    type Resource = wgpu::Buffer;
    type Error = MetalError;
    /// # Safety
    /// Transfer exclusive ownership of an idle, fully initialized buffer.
    /// All CPU writes must be visible to Metal. Keep any external backing
    /// storage live and inaccessible to other users until wgpu releases it.
    unsafe fn import(
        &self,
        external: External<(), metal::Buffer>,
    ) -> Result<wgpu::Buffer, MetalError> {
        let b = external.handle;
        self.check_metal(b.device())?;
        let size = b.length();
        if size == 0 || !size.is_multiple_of(4) || size > self.0.limits().max_buffer_size {
            return Err(MetalError::Buffer);
        }
        let desc = wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        };
        unsafe {
            let native = Hal::buffer_from_raw(
                Retained::from_raw(b.into_ptr().cast()).expect("owned MTLBuffer"),
            );
            Ok(self.0.create_buffer_from_hal::<Api>(native, &desc))
        }
    }
}
