//! WebGPU [`wgpu::ExternalTexture`] integration for zero-copy video and
//! multi-planar texture sampling (`NV12`, `YU12`, `RGBA`, `BGRA`).
//!
//! WebGPU's `texture_external` (created via [`wgpu::Device::create_external_texture`])
//! wraps 1, 2, or 3 underlying plane [`wgpu::TextureView`]s together with a
//! YCbCr-to-RGB conversion matrix, transfer functions, gamut conversion matrix,
//! and visible crop transform. Shaders bind a single `texture_external` and call
//! `textureSampleBaseClampToEdge(tex, sampler, uv)` to sample decoded video
//! frames directly in RGB without manual YUV shader plumbing.

use crate::{Error, conv, texture};
use raw_gpu_handle::{ColorInfo, TextureDescriptor, TextureFormat, TransferFunction};

/// An imported [`wgpu::ExternalTexture`] bundled with its backing
/// [`wgpu::Texture`] and plane views so all resources stay alive together.
#[derive(Debug)]
pub struct ImportedExternalTexture {
    external_texture: wgpu::ExternalTexture,
    texture: wgpu::Texture,
    plane_views: Vec<wgpu::TextureView>,
    descriptor: TextureDescriptor,
}

impl ImportedExternalTexture {
    /// Returns the [`wgpu::ExternalTexture`] ready to bind as
    /// `wgpu::BindingResource::ExternalTexture`.
    #[inline]
    pub fn external_texture(&self) -> &wgpu::ExternalTexture {
        &self.external_texture
    }

    /// Returns the underlying imported [`wgpu::Texture`].
    #[inline]
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// Returns the per-plane [`wgpu::TextureView`]s backing the external texture
    /// (`[Y, CbCr]` for NV12, `[RGBA]` for RGBA/BGRA).
    #[inline]
    pub fn plane_views(&self) -> &[wgpu::TextureView] {
        &self.plane_views
    }

    /// Returns the [`TextureDescriptor`] this external texture was imported from.
    #[inline]
    pub fn descriptor(&self) -> TextureDescriptor {
        self.descriptor
    }
}

/// Builds a [`wgpu::ExternalTextureDescriptor`] from a [`TextureDescriptor`],
/// populating the YUV-to-RGB matrix, transfer functions, gamut matrix, and
/// visible crop transform.
///
/// The destination transfer function defaults to [`TransferFunction::Srgb`] so
/// sampled values are ready for standard sRGB / linear-working-space pipelines
/// (matching WebGPU's `srgb` destination color space).
pub fn build_external_texture_descriptor<'a>(
    desc: &TextureDescriptor,
    label: Option<&'a str>,
) -> Result<wgpu::ExternalTextureDescriptor<'a>, Error> {
    let ext_format = match desc.format {
        TextureFormat::Rgba8Unorm
        | TextureFormat::Rgba8UnormSrgb
        | TextureFormat::Bgra8Unorm
        | TextureFormat::Bgra8UnormSrgb => wgpu::ExternalTextureFormat::Rgba,
        TextureFormat::Nv12 => wgpu::ExternalTextureFormat::Nv12,
        TextureFormat::Yu12 => wgpu::ExternalTextureFormat::Yu12,
        other => return Err(Error::UnsupportedFormat(other)),
    };

    let color_info = desc.color_info.unwrap_or(match ext_format {
        wgpu::ExternalTextureFormat::Rgba => ColorInfo::SRGB,
        wgpu::ExternalTextureFormat::Nv12 | wgpu::ExternalTextureFormat::Yu12 => {
            ColorInfo::BT709_LIMITED
        }
    });

    let visible = desc.effective_visible_rect();
    let sample_transform = visible.sample_transform(desc.width, desc.height);
    let load_transform = visible.load_transform();

    // Identity 3x3 gamut matrix (BT.709 and sRGB share the same primaries).
    let gamut_conversion_matrix = [
        1.0, 0.0, 0.0, // col 0
        0.0, 1.0, 0.0, // col 1
        0.0, 0.0, 1.0, // col 2
    ];

    // When src and dst transfer functions are identical (or for standard SDR
    // video where BT.709/sRGB gamma encoding is preserved directly into the
    // shader), use matching transfer functions so the decoded RGB matches the
    // expected sRGB output cleanly.
    let src_tf = conv::transfer_function_to_wgpu(color_info.transfer);
    let dst_tf = match color_info.transfer {
        TransferFunction::Linear => conv::transfer_function_to_wgpu(TransferFunction::Linear),
        _ => conv::transfer_function_to_wgpu(TransferFunction::Srgb),
    };

    Ok(wgpu::ExternalTextureDescriptor {
        label,
        width: visible.width,
        height: visible.height,
        format: ext_format,
        yuv_conversion_matrix: color_info.yuv_to_rgb_matrix_4x4(),
        gamut_conversion_matrix,
        src_transfer_function: src_tf,
        dst_transfer_function: dst_tf,
        sample_transform,
        load_transform,
    })
}

/// A zero-copy imported video texture (`NV12` or `RGBA`/`BGRA`) with its
/// per-plane [`wgpu::TextureView`]s and color/crop metadata.
///
/// Works on **every** backend that supports the underlying texture format
/// (including Vulkan with `Features::TEXTURE_FORMAT_NV12`, even when
/// `Features::EXTERNAL_TEXTURE` is not yet advertised by `wgpu-hal/vulkan`),
/// and can be upgraded directly to a [`wgpu::ExternalTexture`] via
/// [`try_create_external_texture`](Self::try_create_external_texture) on
/// backends that support `Features::EXTERNAL_TEXTURE`.
#[derive(Debug)]
pub struct ImportedVideoTexture {
    texture: wgpu::Texture,
    plane_views: Vec<wgpu::TextureView>,
    descriptor: TextureDescriptor,
    yuv_to_rgb_matrix: [f32; 16],
    sample_transform: [f32; 6],
}

impl ImportedVideoTexture {
    /// Returns the underlying imported [`wgpu::Texture`].
    #[inline]
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// Returns the per-plane [`wgpu::TextureView`]s (`[Y, CbCr]` for NV12,
    /// `[RGBA]` for RGBA/BGRA).
    #[inline]
    pub fn plane_views(&self) -> &[wgpu::TextureView] {
        &self.plane_views
    }

    /// Returns the `TextureDescriptor` this video texture was imported from.
    #[inline]
    pub fn descriptor(&self) -> TextureDescriptor {
        self.descriptor
    }

    /// Returns the 4x4 column-major YCbCr-to-RGB matrix matching
    /// [`ColorInfo::yuv_to_rgb_matrix_4x4`].
    #[inline]
    pub fn yuv_to_rgb_matrix(&self) -> [f32; 16] {
        self.yuv_to_rgb_matrix
    }

    /// Returns the 3x2 column-major UV crop transform matching
    /// [`raw_gpu_handle::VisibleRect::sample_transform`].
    #[inline]
    pub fn sample_transform(&self) -> [f32; 6] {
        self.sample_transform
    }

    /// Wraps this video texture's plane views in a WebGPU
    /// [`wgpu::ExternalTexture`] if `device` has
    /// `wgpu::Features::EXTERNAL_TEXTURE` enabled.
    pub fn try_create_external_texture(
        &self,
        device: &wgpu::Device,
        label: Option<&str>,
    ) -> Result<wgpu::ExternalTexture, Error> {
        let refs: Vec<&wgpu::TextureView> = self.plane_views.iter().collect();
        create_external_texture_from_planes(device, &self.descriptor, &refs, label)
    }
}

/// Imports a shared video texture (`NV12` or `RGBA`/`BGRA`) into `device` and
/// prepares its per-plane views (`Plane0` `R8Unorm` Y + `Plane1` `Rg8Unorm`
/// CbCr for `NV12`), YUV-to-RGB matrix, and visible crop transform.
///
/// # Safety
/// Same safety preconditions as [`texture::import_texture`].
pub unsafe fn import_video_texture(
    device: &wgpu::Device,
    desc: &TextureDescriptor,
    label: Option<&str>,
) -> Result<ImportedVideoTexture, Error> {
    let ext_desc = build_external_texture_descriptor(desc, label)?;
    let wgpu_tex = unsafe {
        texture::import_texture(device, desc, wgpu::TextureUsages::TEXTURE_BINDING, label)
    }?;

    let plane_views = match ext_desc.format {
        wgpu::ExternalTextureFormat::Rgba => {
            vec![wgpu_tex.create_view(&wgpu::TextureViewDescriptor::default())]
        }
        wgpu::ExternalTextureFormat::Nv12 => {
            let y_view = wgpu_tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("nv12-plane0-y"),
                format: Some(wgpu::TextureFormat::R8Unorm),
                dimension: Some(wgpu::TextureViewDimension::D2),
                aspect: wgpu::TextureAspect::Plane0,
                ..Default::default()
            });
            let uv_view = wgpu_tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("nv12-plane1-uv"),
                format: Some(wgpu::TextureFormat::Rg8Unorm),
                dimension: Some(wgpu::TextureViewDimension::D2),
                aspect: wgpu::TextureAspect::Plane1,
                ..Default::default()
            });
            vec![y_view, uv_view]
        }
        wgpu::ExternalTextureFormat::Yu12 => {
            return Err(Error::InvalidDescriptor(
                "3-plane YU12 requires separate plane textures; use create_external_texture_from_planes",
            ));
        }
    };

    Ok(ImportedVideoTexture {
        texture: wgpu_tex,
        plane_views,
        descriptor: *desc,
        yuv_to_rgb_matrix: ext_desc.yuv_conversion_matrix,
        sample_transform: ext_desc.sample_transform,
    })
}

/// Imports a shared texture (such as an `NV12` video decode frame or `RGBA`
/// DMA-BUF) directly into a [`wgpu::ExternalTexture`].
///
/// Requires `wgpu::Features::EXTERNAL_TEXTURE` on `device` (and
/// `wgpu::Features::TEXTURE_FORMAT_NV12` when `desc.format == TextureFormat::Nv12`).
///
/// # Safety
/// Same safety preconditions as [`texture::import_texture`].
pub unsafe fn import_external_texture(
    device: &wgpu::Device,
    desc: &TextureDescriptor,
    label: Option<&str>,
) -> Result<ImportedExternalTexture, Error> {
    if !device.features().contains(wgpu::Features::EXTERNAL_TEXTURE) {
        return Err(Error::MissingFeature("EXTERNAL_TEXTURE"));
    }

    let video = unsafe { import_video_texture(device, desc, label) }?;
    let external_texture = video.try_create_external_texture(device, label)?;

    Ok(ImportedExternalTexture {
        external_texture,
        texture: video.texture,
        plane_views: video.plane_views,
        descriptor: video.descriptor,
    })
}

/// Wraps already-imported plane [`wgpu::TextureView`]s (1 plane for RGBA,
/// 2 planes for NV12, or 3 planes for YU12/I420) into a [`wgpu::ExternalTexture`]
/// using the color space and crop metadata from `desc`.
pub fn create_external_texture_from_planes(
    device: &wgpu::Device,
    desc: &TextureDescriptor,
    planes: &[&wgpu::TextureView],
    label: Option<&str>,
) -> Result<wgpu::ExternalTexture, Error> {
    if !device.features().contains(wgpu::Features::EXTERNAL_TEXTURE) {
        return Err(Error::MissingFeature("EXTERNAL_TEXTURE"));
    }
    let ext_desc = build_external_texture_descriptor(desc, label)?;
    if planes.len() != ext_desc.num_planes() {
        return Err(Error::InvalidDescriptor(
            "number of supplied plane views does not match ExternalTextureFormat",
        ));
    }
    Ok(device.create_external_texture(&ext_desc, planes))
}
