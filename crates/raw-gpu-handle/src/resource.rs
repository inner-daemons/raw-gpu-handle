//! Memory, buffer, texture, and DMA-BUF layout descriptors.

use crate::{ColorInfo, DeviceId, RawMemoryHandle, VisibleRect};

/// Maximum number of memory planes supported in a single [`TextureDescriptor`]
/// (matches DRM/KMS and Vulkan multi-planar limits).
pub const MAX_PLANES: usize = 4;

/// Standard DRM linear format modifier (`DRM_FORMAT_MOD_LINEAR`).
pub const DRM_FORMAT_MOD_LINEAR: u64 = 0;

/// Sentinel DRM format modifier indicating an implicit / unspecified modifier
/// (`DRM_FORMAT_MOD_INVALID`).
pub const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

/// Constructs a 32-bit DRM FourCC code from four ASCII bytes.
#[inline]
pub const fn fourcc(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// Describes a shareable backing GPU memory allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryDescriptor {
    /// Platform handle to the external memory or resource.
    pub handle: RawMemoryHandle,
    /// Physical device and driver that allocated this memory.
    pub device_id: DeviceId,
    /// Total byte size of the underlying exported allocation.
    pub allocation_size: u64,
    /// Byte offset from the start of the allocation to the resource.
    pub offset: u64,
    /// Usable byte size of the resource starting at [`offset`](Self::offset).
    pub size: u64,
    /// Guaranteed byte alignment of the resource within the allocation.
    pub alignment: u64,
    /// Whether the memory was allocated as a dedicated allocation for a single
    /// buffer or image (`VK_KHR_dedicated_allocation` / CUDA
    /// `CUDA_EXTERNAL_MEMORY_DEDICATED`).
    ///
    /// Required to be `true` on many drivers for cross-API textures and Win32 /
    /// DMA-BUF handles.
    pub dedicated: bool,
}

/// Intended GPU usage flags for a shared buffer.
///
/// Implemented as a lightweight zero-dependency bitmask compatible with
/// `#![no_std]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct BufferUsage(u32);

impl BufferUsage {
    /// Empty usage flags.
    pub const EMPTY: Self = Self(0);
    /// Buffer can be used as the source of a copy/transfer command.
    pub const COPY_SRC: Self = Self(1 << 0);
    /// Buffer can be used as the destination of a copy/transfer command.
    pub const COPY_DST: Self = Self(1 << 1);
    /// Buffer can be bound as a uniform / constant buffer.
    pub const UNIFORM: Self = Self(1 << 2);
    /// Buffer can be bound as a read/write storage buffer (SSBO / UAV).
    pub const STORAGE: Self = Self(1 << 3);
    /// Buffer can be bound as a vertex buffer.
    pub const VERTEX: Self = Self(1 << 4);
    /// Buffer can be bound as an index buffer.
    pub const INDEX: Self = Self(1 << 5);
    /// Buffer can be used for indirect draw / dispatch arguments.
    pub const INDIRECT: Self = Self(1 << 6);

    /// Creates a `BufferUsage` from raw bits.
    #[inline]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & ((1 << 7) - 1))
    }

    /// Returns the raw bit representation.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` if no flags are set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if all flags in `other` are set in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` if any flag in `other` is set in `self`.
    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Combines two usage bitmasks.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl core::ops::BitOr for BufferUsage {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl core::ops::BitOrAssign for BufferUsage {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Complete description needed to import a shared GPU buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferDescriptor {
    /// Backing external memory allocation and sub-range.
    pub memory: MemoryDescriptor,
    /// Usage flags the buffer was created with and may be imported with.
    pub usage: BufferUsage,
}

/// Intended GPU usage flags for a shared texture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct TextureUsage(u32);

impl TextureUsage {
    /// Empty usage flags.
    pub const EMPTY: Self = Self(0);
    /// Texture can be used as the source of a copy/transfer command.
    pub const COPY_SRC: Self = Self(1 << 0);
    /// Texture can be used as the destination of a copy/transfer command.
    pub const COPY_DST: Self = Self(1 << 1);
    /// Texture can be sampled in shaders (SRV / `SAMPLED`).
    pub const TEXTURE_BINDING: Self = Self(1 << 2);
    /// Texture can be bound as a read/write storage image (UAV / `STORAGE`).
    pub const STORAGE_BINDING: Self = Self(1 << 3);
    /// Texture can be rendered into as a color/depth attachment (RTV / DSV).
    pub const RENDER_ATTACHMENT: Self = Self(1 << 4);
    /// Texture can be written to by a hardware video decoder (`VIDEO_DECODE_DST`).
    pub const VIDEO_DECODE_DST: Self = Self(1 << 5);

    /// Creates a `TextureUsage` from raw bits.
    #[inline]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & ((1 << 6) - 1))
    }

    /// Returns the raw bit representation.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` if no flags are set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if all flags in `other` are set in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` if any flag in `other` is set in `self`.
    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Combines two usage bitmasks.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl core::ops::BitOr for TextureUsage {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl core::ops::BitOrAssign for TextureUsage {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Dimensionality of a shared texture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureDimension {
    /// 1D texture.
    D1,
    /// 2D texture (or 2D array when `depth_or_array_layers > 1`).
    #[default]
    D2,
    /// 3D volumetric texture.
    D3,
}

/// Memory tiling / layout mode of a shared texture.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureTiling {
    /// Driver-opaque optimal tiling (`VK_IMAGE_TILING_OPTIMAL`).
    /// Requires both sides to share the same driver (`driver_uuid`).
    #[default]
    Optimal,
    /// Linear row-major layout (`VK_IMAGE_TILING_LINEAR`).
    /// Per-plane strides/offsets are stored in [`TextureDescriptor::planes`].
    Linear,
    /// Explicit Linux DRM format modifier (`VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT`).
    ///
    /// Use [`DRM_FORMAT_MOD_LINEAR`] (`0`) for linear DMA-BUFs or a
    /// driver-negotiated modifier for tiled/compressed DMA-BUFs.
    DrmModifier(u64),
}

/// Cross-API image layout / resource state at handoff time.
///
/// Recording the image layout at export/handoff time allows the importing API
/// (such as `wgpu::Device::create_texture_from_hal` or Vulkan/D3D12 barriers)
/// to preserve existing pixel contents instead of discarding them via an
/// `UNDEFINED` layout transition.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureLayout {
    /// Contents are uninitialized or may be discarded (`VK_IMAGE_LAYOUT_UNDEFINED`).
    #[default]
    Undefined,
    /// General layout (`VK_IMAGE_LAYOUT_GENERAL` / `D3D12_RESOURCE_STATE_COMMON`).
    /// Most portable layout for cross-API handoff.
    General,
    /// Optimized for shader sampling (`VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`).
    ShaderReadOnly,
    /// Optimized as copy source (`VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL`).
    TransferSrc,
    /// Optimized as copy destination (`VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL`).
    TransferDst,
    /// Color render target (`VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL`).
    ColorAttachment,
    /// Presentation layout (`VK_IMAGE_LAYOUT_PRESENT_SRC_KHR`).
    Present,
}

/// Cross-API pixel format covering standard color and multi-planar video formats.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureFormat {
    /// 8-bit single-channel unsigned normalized (`R8_UNORM`).
    R8Unorm,
    /// 16-bit single-channel unsigned normalized (`R16_UNORM`).
    R16Unorm,
    /// 8-bit two-channel unsigned normalized (`R8G8_UNORM`).
    Rg8Unorm,
    /// 16-bit two-channel unsigned normalized (`R16G16_UNORM`).
    Rg16Unorm,
    /// 8-bit RGBA unsigned normalized (`R8G8B8A8_UNORM`, DRM `AB24`).
    Rgba8Unorm,
    /// 8-bit RGBA sRGB (`R8G8B8A8_SRGB`).
    Rgba8UnormSrgb,
    /// 8-bit BGRA unsigned normalized (`B8G8R8A8_UNORM`, DRM `AR24`).
    Bgra8Unorm,
    /// 8-bit BGRA sRGB (`B8G8R8A8_SRGB`).
    Bgra8UnormSrgb,
    /// 10-bit RGB + 2-bit alpha unsigned normalized (`A2B10G10R10_UNORM_PACK32`, DRM `AB30`).
    Rgb10a2Unorm,
    /// 16-bit floating-point RGBA (`R16G16B16A16_SFLOAT`, DRM `AB4H`).
    Rgba16Float,
    /// 32-bit floating-point RGBA (`R32G32B32A32_SFLOAT`).
    Rgba32Float,
    /// 8-bit 4:2:0 semi-planar YCbCr (`NV12`): Plane 0 = `R8` Y, Plane 1 = half-res `Rg8` CbCr.
    ///
    /// Corresponds to `VK_FORMAT_G8_B8R8_2PLANE_420_UNORM`, `DXGI_FORMAT_NV12`,
    /// `DRM_FORMAT_NV12`, and `wgpu::TextureFormat::NV12`.
    Nv12,
    /// 10-bit (in 16-bit MSB-aligned words) 4:2:0 semi-planar YCbCr (`P010`):
    /// Plane 0 = `R16` Y, Plane 1 = half-res `Rg16` CbCr.
    ///
    /// Corresponds to `VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16`,
    /// `DXGI_FORMAT_P010`, `DRM_FORMAT_P010`, and `wgpu::TextureFormat::P010`.
    P010,
    /// 8-bit 4:2:0 3-plane YCbCr (`I420` / `YU12`): Plane 0 = `R8` Y, Plane 1 = `R8` Cb, Plane 2 = `R8` Cr.
    ///
    /// Corresponds to `VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM` and `DRM_FORMAT_YUV420`.
    Yu12,
}

impl TextureFormat {
    /// Returns the number of memory planes for this format.
    #[inline]
    pub const fn plane_count(self) -> u8 {
        match self {
            Self::Nv12 | Self::P010 => 2,
            Self::Yu12 => 3,
            _ => 1,
        }
    }

    /// Returns `true` if this is a multi-planar YCbCr video format.
    #[inline]
    pub const fn is_multi_planar(self) -> bool {
        self.plane_count() > 1
    }

    /// Returns the Linux DRM FourCC code for this format, if a standard
    /// mapping exists.
    ///
    /// Note that DRM FourCCs encode channels in little-endian memory order
    /// (e.g., `AB24` = `DRM_FORMAT_ABGR8888` has bytes `[R, G, B, A]`).
    #[inline]
    pub const fn drm_fourcc(self) -> Option<u32> {
        match self {
            Self::R8Unorm => Some(fourcc(b'R', b'8', b' ', b' ')),
            Self::R16Unorm => Some(fourcc(b'R', b'1', b'6', b' ')),
            Self::Rg8Unorm => Some(fourcc(b'G', b'R', b'8', b'8')),
            Self::Rg16Unorm => Some(fourcc(b'G', b'R', b'3', b'2')),
            Self::Rgba8Unorm | Self::Rgba8UnormSrgb => Some(fourcc(b'A', b'B', b'2', b'4')),
            Self::Bgra8Unorm | Self::Bgra8UnormSrgb => Some(fourcc(b'A', b'R', b'2', b'4')),
            Self::Rgb10a2Unorm => Some(fourcc(b'A', b'B', b'3', b'0')),
            Self::Rgba16Float => Some(fourcc(b'A', b'B', b'4', b'H')),
            Self::Nv12 => Some(fourcc(b'N', b'V', b'1', b'2')),
            Self::P010 => Some(fourcc(b'P', b'0', b'1', b'0')),
            Self::Yu12 => Some(fourcc(b'Y', b'U', b'1', b'2')),
            Self::Rgba32Float => None,
        }
    }

    /// Maps a standard Linux DRM FourCC code to a linear [`TextureFormat`].
    #[inline]
    pub const fn from_drm_fourcc(code: u32) -> Option<Self> {
        const R8: u32 = fourcc(b'R', b'8', b' ', b' ');
        const R16: u32 = fourcc(b'R', b'1', b'6', b' ');
        const GR88: u32 = fourcc(b'G', b'R', b'8', b'8');
        const GR32: u32 = fourcc(b'G', b'R', b'3', b'2');
        const AB24: u32 = fourcc(b'A', b'B', b'2', b'4');
        const XB24: u32 = fourcc(b'X', b'B', b'2', b'4');
        const AR24: u32 = fourcc(b'A', b'R', b'2', b'4');
        const XR24: u32 = fourcc(b'X', b'R', b'2', b'4');
        const AB30: u32 = fourcc(b'A', b'B', b'3', b'0');
        const AB4H: u32 = fourcc(b'A', b'B', b'4', b'H');
        const NV12: u32 = fourcc(b'N', b'V', b'1', b'2');
        const P010: u32 = fourcc(b'P', b'0', b'1', b'0');
        const YU12: u32 = fourcc(b'Y', b'U', b'1', b'2');

        match code {
            R8 => Some(Self::R8Unorm),
            R16 => Some(Self::R16Unorm),
            GR88 => Some(Self::Rg8Unorm),
            GR32 => Some(Self::Rg16Unorm),
            AB24 | XB24 => Some(Self::Rgba8Unorm),
            AR24 | XR24 => Some(Self::Bgra8Unorm),
            AB30 => Some(Self::Rgb10a2Unorm),
            AB4H => Some(Self::Rgba16Float),
            NV12 => Some(Self::Nv12),
            P010 => Some(Self::P010),
            YU12 => Some(Self::Yu12),
            _ => None,
        }
    }
}

/// Memory layout of a single texture plane (used for linear images, DMA-BUF,
/// and multi-planar video surfaces).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PlaneLayout {
    /// Byte offset from the start of the plane's memory object.
    pub offset: u64,
    /// Stride in bytes between consecutive rows (`rowPitch`).
    pub row_pitch: u64,
    /// Stride in bytes between array layers (`arrayPitch`, `0` if unused).
    pub array_pitch: u64,
    /// Stride in bytes between 3D depth slices (`depthPitch`, `0` if unused).
    pub depth_pitch: u64,
    /// Total byte size of the plane (`0` if unspecified).
    pub size: u64,
    /// Optional separate memory handle for disjoint multi-plane DMA-BUFs where
    /// this plane lives in a distinct allocation from [`TextureDescriptor::memory`].
    pub handle: Option<RawMemoryHandle>,
}

/// Complete description needed to import a shared GPU texture (including
/// DMA-BUFs and multi-planar video frames).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureDescriptor {
    /// Primary backing external memory allocation.
    pub memory: MemoryDescriptor,
    /// Coded width in texels.
    pub width: u32,
    /// Coded height in texels.
    pub height: u32,
    /// Depth (for 3D textures) or array layer count (for 2D arrays; `1` for normal 2D).
    pub depth_or_array_layers: u32,
    /// Number of mip levels (typically `1` for shared textures).
    pub mip_level_count: u32,
    /// MSAA sample count (typically `1` for shared textures).
    pub sample_count: u32,
    /// Texture dimensionality (`D1`, `D2`, or `D3`).
    pub dimension: TextureDimension,
    /// Pixel format (single-plane RGBA/BGRA/etc. or multi-planar NV12/P010/YU12).
    pub format: TextureFormat,
    /// Tiling / DRM format modifier.
    pub tiling: TextureTiling,
    /// Intended GPU usage flags.
    pub usage: TextureUsage,
    /// Layout / resource state of the texture at handoff time.
    pub layout: TextureLayout,
    /// Number of valid entries in [`planes`](Self::planes) (`0` for opaque optimal tiling).
    pub plane_count: u8,
    /// Per-plane memory layouts (offsets, row pitches, optional disjoint handles).
    pub planes: [PlaneLayout; MAX_PLANES],
    /// Optional color space / YUV conversion metadata (primarily for video frames
    /// and WebGPU `ExternalTexture` import).
    pub color_info: Option<ColorInfo>,
    /// Optional visible sub-rectangle within the coded dimensions (for example,
    /// cropping macroblock-aligned decoded video).
    pub visible_rect: Option<VisibleRect>,
}

impl TextureDescriptor {
    /// Returns the active slice of plane layouts (`&self.planes[..plane_count]`).
    #[inline]
    pub fn plane_layouts(&self) -> &[PlaneLayout] {
        let count = (self.plane_count as usize).min(MAX_PLANES);
        &self.planes[..count]
    }

    /// Returns the effective visible rectangle (explicit [`visible_rect`](Self::visible_rect)
    /// or the full `(0, 0, width, height)` extent).
    #[inline]
    pub const fn effective_visible_rect(&self) -> VisibleRect {
        match self.visible_rect {
            Some(rect) => rect,
            None => VisibleRect::new(0, 0, self.width, self.height),
        }
    }

    /// Returns `true` if any plane uses a separate disjoint memory handle.
    pub fn is_disjoint(&self) -> bool {
        self.plane_layouts().iter().any(|p| p.handle.is_some())
    }
}
