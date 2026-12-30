//! Color space, YUV conversion, and visible crop metadata for video and
//! WebGPU `ExternalTexture` interoperability.
//!
//! Video decoders (Vulkan Video, VA-API, DXVA/D3D12 Video, NVDEC, VideoToolbox)
//! commonly output multi-planar YCbCr surfaces (such as NV12 or P010) whose
//! coded dimensions are padded to macroblock/CTU boundaries (e.g. `1920x1088`
//! for `1920x1080` H.264 video). Carrying [`ColorInfo`] and [`VisibleRect`]
//! alongside [`TextureDescriptor`](crate::TextureDescriptor) lets consumers such
//! as WebGPU / `wgpu::ExternalTexture` construct accurate YUV-to-RGB color
//! pipelines and crop transforms without out-of-band guesswork.

/// YCbCr-to-RGB color matrix standard.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum YuvColorSpace {
    /// Identity (already RGB / RGBA).
    Identity,
    /// ITU-R BT.601 (SDTV).
    Bt601,
    /// ITU-R BT.709 (HDTV, default for most H.264/H.265/AV1 HD video).
    #[default]
    Bt709,
    /// ITU-R BT.2020 (UHD / HDR).
    Bt2020,
}

/// Numeric sample range of YCbCr / RGB components.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorRange {
    /// Limited ("video" / "TV") range: Y in `[16, 235]`, Cb/Cr in `[16, 240]` (for 8-bit).
    #[default]
    Limited,
    /// Full ("PC" / "JPEG") range: Y, Cb, Cr in `[0, 255]` (for 8-bit).
    Full,
}

/// Electro-optical transfer function (gamma curve).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TransferFunction {
    /// Standard sRGB transfer curve.
    #[default]
    Srgb,
    /// ITU-R BT.709 / BT.601 / BT.2020 SDR transfer curve.
    Bt709,
    /// Linear light (identity transfer function).
    Linear,
    /// Perceptual Quantizer (SMPTE ST 2084 / HDR10).
    Pq,
    /// Hybrid Log-Gamma (ARIB STD-B67).
    Hlg,
}

/// Complete color interpretation metadata for a shared texture or video frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColorInfo {
    /// YCbCr-to-RGB matrix standard.
    pub yuv_color_space: YuvColorSpace,
    /// Sample value range (limited vs full).
    pub range: ColorRange,
    /// Source transfer function.
    pub transfer: TransferFunction,
}

impl ColorInfo {
    /// Standard HD SDR video (BT.709, limited range, BT.709 transfer).
    pub const BT709_LIMITED: Self = Self {
        yuv_color_space: YuvColorSpace::Bt709,
        range: ColorRange::Limited,
        transfer: TransferFunction::Bt709,
    };

    /// Standard HD SDR video with full range (BT.709, full range, BT.709 transfer).
    pub const BT709_FULL: Self = Self {
        yuv_color_space: YuvColorSpace::Bt709,
        range: ColorRange::Full,
        transfer: TransferFunction::Bt709,
    };

    /// Standard SD video (BT.601, limited range, BT.709 transfer).
    pub const BT601_LIMITED: Self = Self {
        yuv_color_space: YuvColorSpace::Bt601,
        range: ColorRange::Limited,
        transfer: TransferFunction::Bt709,
    };

    /// Standard sRGB RGBA image.
    pub const SRGB: Self = Self {
        yuv_color_space: YuvColorSpace::Identity,
        range: ColorRange::Full,
        transfer: TransferFunction::Srgb,
    };

    /// Computes a 4x4 column-major YCbCr-to-RGBA conversion matrix for normalized
    /// `[0.0, 1.0]` input plane samples `(Y, Cb, Cr, 1.0)`.
    ///
    /// The layout matches `wgpu::ExternalTextureDescriptor::yuv_conversion_matrix`
    /// and WGSL `mat4x4<f32>` column-major order:
    /// `rgb = (M * vec4(y, cb, cr, 1.0)).rgb`.
    pub const fn yuv_to_rgb_matrix_4x4(&self) -> [f32; 16] {
        let (kr, kb) = match self.yuv_color_space {
            YuvColorSpace::Identity => {
                return [
                    1.0, 0.0, 0.0, 0.0, // col 0
                    0.0, 1.0, 0.0, 0.0, // col 1
                    0.0, 0.0, 1.0, 0.0, // col 2
                    0.0, 0.0, 0.0, 1.0, // col 3
                ];
            }
            YuvColorSpace::Bt601 => (0.299_f32, 0.114_f32),
            YuvColorSpace::Bt709 => (0.2126_f32, 0.0722_f32),
            YuvColorSpace::Bt2020 => (0.2627_f32, 0.0593_f32),
        };
        let kg = 1.0 - kr - kb;

        let (y_scale, uv_scale, y_bias) = match self.range {
            ColorRange::Limited => (255.0 / 219.0, 255.0 / 224.0, 16.0 / 255.0),
            ColorRange::Full => (1.0, 1.0, 0.0),
        };
        let uv_bias = 128.0 / 255.0;

        // Standard YCbCr -> RGB coefficients:
        // R = Y' + 2*(1 - Kr) * Cr'
        // G = Y' - (2*Kb*(1 - Kb)/Kg) * Cb' - (2*Kr*(1 - Kr)/Kg) * Cr'
        // B = Y' + 2*(1 - Kb) * Cb'
        let r_y = y_scale;
        let g_y = y_scale;
        let b_y = y_scale;

        let r_cb = 0.0;
        let g_cb = -uv_scale * 2.0 * kb * (1.0 - kb) / kg;
        let b_cb = uv_scale * 2.0 * (1.0 - kb);

        let r_cr = uv_scale * 2.0 * (1.0 - kr);
        let g_cr = -uv_scale * 2.0 * kr * (1.0 - kr) / kg;
        let b_cr = 0.0;

        let r_off = -r_y * y_bias - r_cb * uv_bias - r_cr * uv_bias;
        let g_off = -g_y * y_bias - g_cb * uv_bias - g_cr * uv_bias;
        let b_off = -b_y * y_bias - b_cb * uv_bias - b_cr * uv_bias;

        // Column-major 4x4 matrix
        [
            r_y, g_y, b_y, 0.0, // col 0 (Y)
            r_cb, g_cb, b_cb, 0.0, // col 1 (Cb)
            r_cr, g_cr, b_cr, 0.0, // col 2 (Cr)
            r_off, g_off, b_off, 1.0, // col 3 (translation / alpha)
        ]
    }
}

impl Default for ColorInfo {
    fn default() -> Self {
        Self::BT709_LIMITED
    }
}

/// Sub-rectangle of valid visible pixels inside a coded texture (for example,
/// cropping a `1920x1088` macroblock-aligned H.264 decode surface to `1920x1080`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VisibleRect {
    /// Horizontal offset in texels from the left edge.
    pub x: u32,
    /// Vertical offset in texels from the top edge.
    pub y: u32,
    /// Visible width in texels.
    pub width: u32,
    /// Visible height in texels.
    pub height: u32,
}

impl VisibleRect {
    /// Creates a new visible rectangle.
    #[inline]
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Computes a 3x2 column-major affine transform for normalized sample
    /// coordinates `[0, 1] -> [x/coded_w, (x+w)/coded_w]`, matching
    /// `wgpu::ExternalTextureDescriptor::sample_transform`.
    #[inline]
    pub fn sample_transform(&self, coded_width: u32, coded_height: u32) -> [f32; 6] {
        let sx = self.width as f32 / coded_width.max(1) as f32;
        let sy = self.height as f32 / coded_height.max(1) as f32;
        let tx = self.x as f32 / coded_width.max(1) as f32;
        let ty = self.y as f32 / coded_height.max(1) as f32;
        [sx, 0.0, 0.0, sy, tx, ty]
    }

    /// Computes a 3x2 column-major affine transform for texel load coordinates,
    /// matching `wgpu::ExternalTextureDescriptor::load_transform`.
    #[inline]
    pub fn load_transform(&self) -> [f32; 6] {
        [1.0, 0.0, 0.0, 1.0, self.x as f32, self.y as f32]
    }
}
