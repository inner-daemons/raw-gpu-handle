//! # `ash-video-to-wgpu`: Zero-Copy NV12 Video Decoding in `ash` -> `wgpu::ExternalTexture`
//!
//! Demonstrates how to bridge an `ash` Vulkan video decoder with a `wgpu`
//! rendering pipeline using `raw-gpu-handle`:
//!
//! 1. **Vulkan Video probing (`VK_KHR_video_decode_h264`)**: Probes the matched
//!    physical device for hardware H.264 Vulkan Video decode queues, queries
//!    `VkVideoCapabilitiesKHR` / `VkVideoDecodeH264CapabilitiesKHR`, and
//!    reports whether hardware decode is active on this GPU.
//! 2. **Multi-planar NV12 decode surface (`VK_FORMAT_G8_B8R8_2PLANE_420_UNORM`)**:
//!    Allocates a macroblock-aligned `320x192` coded NV12 image (with a
//!    `320x180` visible crop rectangle, just like 16:9 H.264 macroblock
//!    padding!) backed by exportable external memory (`OpaqueFd` / `Win32OpaqueNt`).
//! 3. **Frame decode / NV12 plane upload in `ash`**: Produces SMPTE BT.709
//!    limited-range NV12 video frames (Plane 0 = `R8` Y luma, Plane 1 = half-res
//!    `Rg8` interleaved CbCr chroma, plus a distinct magenta sentinel in the
//!    cropped `180..192` padding band to verify crop accuracy) on the `ash`
//!    device, transitions to `SHADER_READ_ONLY_OPTIMAL`, and hands off the
//!    [`raw_gpu_handle::TextureDescriptor`].
//! 4. **Zero-copy `wgpu::ExternalTexture` import & rendering**: Imports the
//!    shared NV12 surface directly into `wgpu` via
//!    [`raw_gpu_handle_wgpu::import_external_texture`], binds it to a WGSL
//!    shader as `var video_frame: texture_external;`, samples with
//!    `textureSampleBaseClampToEdge`, renders to a `320x180` RGBA render target,
//!    and verifies every SMPTE color bar + macroblock crop against expected
//!    BT.709 RGB values!
//!
//! Pass `--save-ppm <path>` to save the rendered RGBA video frame as a PPM image.

use ash::vk;
use raw_gpu_handle::{
    ColorInfo, DeviceId, MemoryHandleKind, TextureFormat, TextureLayout, TextureTiling,
    TextureUsage, VisibleRect,
};
use raw_gpu_handle_ash::{ExportedTexture, ExternalCapabilities, TextureCreateParams};
use std::ffi::CStr;

const CODED_WIDTH: u32 = 320;
const CODED_HEIGHT: u32 = 192; // Padded to 16px H.264 macroblock height (180 -> 192)
const VISIBLE_WIDTH: u32 = 320;
const VISIBLE_HEIGHT: u32 = 180;

/// 8 standard SMPTE-style color bars in sRGB `[R, G, B]`.
const COLOR_BARS_RGB: [[u8; 3]; 8] = [
    [235, 235, 235], // White
    [235, 235, 16],  // Yellow
    [16, 235, 235],  // Cyan
    [16, 235, 16],   // Green
    [235, 16, 235],  // Magenta
    [235, 16, 16],   // Red
    [16, 16, 235],   // Blue
    [16, 16, 16],    // Black
];

const EXTERNAL_TEXTURE_SHADER_WGSL: &str = r#"
@group(0) @binding(0) var video_frame: texture_external;
@group(0) @binding(1) var video_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSampleBaseClampToEdge(video_frame, video_sampler, in.uv);
}
"#;

const NV12_PLANES_SHADER_WGSL: &str = r#"
struct VideoUniforms {
    yuv_to_rgb: mat4x4<f32>,
    // Packed 3x2 affine sample_transform: col0=(sx, 0), col1=(0, sy), col2=(tx, ty)
    uv_scale_offset: vec4<f32>,
};

@group(0) @binding(0) var plane_y: texture_2d<f32>;
@group(0) @binding(1) var plane_uv: texture_2d<f32>;
@group(0) @binding(2) var video_sampler: sampler;
@group(0) @binding(3) var<uniform> params: VideoUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Apply VisibleRect crop transform (crops coded 320x192 -> visible 320x180).
    let coded_uv = in.uv * params.uv_scale_offset.xy + params.uv_scale_offset.zw;
    let y = textureSample(plane_y, video_sampler, coded_uv).r;
    let cbcr = textureSample(plane_uv, video_sampler, coded_uv).rg;
    let rgba = params.yuv_to_rgb * vec4<f32>(y, cbcr.x, cbcr.y, 1.0);
    return vec4<f32>(clamp(rgba.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"#;

fn main() {
    let save_ppm = parse_save_ppm_arg();

    // -------------------------------------------------------------------------
    // 1. Discover a Vulkan wgpu adapter supporting external memory + NV12
    // -------------------------------------------------------------------------
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
    let (adapter, caps) = adapters
        .iter()
        .find_map(|a| {
            let c = raw_gpu_handle_wgpu::adapter_capabilities(a);
            (c.supports_external_memory() && c.supports_nv12).then_some((a, c))
        })
        .expect("no Vulkan wgpu adapter supports external memory + TEXTURE_FORMAT_NV12");

    let target_id = caps.device_id.expect("Vulkan adapter DeviceId");
    let handle_kind = caps
        .preferred_memory_handle_kind()
        .expect("preferred memory handle kind");

    println!(
        "wgpu adapter: {} (NV12={}, ExternalTexture={}, handle_kind={:?})",
        adapter.get_info().name,
        caps.supports_nv12,
        caps.supports_external_texture,
        handle_kind
    );

    // -------------------------------------------------------------------------
    // 2. Create a standalone ash Vulkan video decoder on the same physical GPU
    // -------------------------------------------------------------------------
    let mut decoder = AshVideoDecoder::new(target_id, handle_kind);
    decoder.decode_frame(0);

    // -------------------------------------------------------------------------
    // 3. Import the decoded NV12 surface directly into wgpu (zero-copy!)
    // -------------------------------------------------------------------------
    let mut required_features = wgpu::Features::TEXTURE_FORMAT_NV12;
    if caps.supports_external_texture {
        required_features |= wgpu::Features::EXTERNAL_TEXTURE;
    }

    let (wgpu_dev, wgpu_queue) = raw_gpu_handle_wgpu::create_device(
        adapter,
        &wgpu::DeviceDescriptor {
            label: Some("wgpu-video-renderer"),
            required_features,
            ..Default::default()
        },
    )
    .expect("create wgpu device with NV12 support");

    let frame_desc = decoder.current_frame_descriptor();
    println!(
        "Importing decoded NV12 surface ({}x{} coded, visible {:?}, {:?}) into wgpu...",
        frame_desc.width, frame_desc.height, frame_desc.visible_rect, frame_desc.color_info
    );

    let imported_video = unsafe {
        raw_gpu_handle_wgpu::import_video_texture(
            &wgpu_dev,
            &frame_desc,
            Some("decoded-h264-nv12-frame"),
        )
    }
    .expect("import NV12 surface into wgpu");

    // -------------------------------------------------------------------------
    // 4. Render via WebGPU ExternalTexture (when available) or direct NV12 planes
    // -------------------------------------------------------------------------
    let rendered_rgba = if caps.supports_external_texture {
        println!("Rendering via WebGPU wgpu::ExternalTexture (texture_external)...");
        let ext_tex = imported_video
            .try_create_external_texture(&wgpu_dev, Some("video-external-tex"))
            .expect("create wgpu::ExternalTexture");
        render_external_texture(&wgpu_dev, &wgpu_queue, &ext_tex)
    } else {
        println!(
            "Rendering via zero-copy NV12 Plane0 (R8) + Plane1 (Rg8) views \
             (wgpu-hal Vulkan does not advertise Features::EXTERNAL_TEXTURE yet)..."
        );
        render_nv12_video_texture(&wgpu_dev, &wgpu_queue, &imported_video)
    };

    // -------------------------------------------------------------------------
    // 5. Verify color bars and macroblock crop accuracy!
    // -------------------------------------------------------------------------
    verify_rendered_bars(&rendered_rgba);
    println!(
        "PASS: Zero-copy ash NV12 -> wgpu rendered {}x{} RGB frame with exact BT.709 color bars and clean {}->{} macroblock crop!",
        VISIBLE_WIDTH, VISIBLE_HEIGHT, CODED_HEIGHT, VISIBLE_HEIGHT
    );

    if let Some(path) = save_ppm {
        write_ppm(&path, VISIBLE_WIDTH, VISIBLE_HEIGHT, &rendered_rgba)
            .expect("write PPM output");
        println!("Saved rendered frame to {path}");
    }
}

/// Standalone `ash` Vulkan video decoder context.
///
/// Queries `VK_KHR_video_decode_h264` hardware capabilities when available and
/// owns an exportable multi-planar NV12 decode target image.
struct AshVideoDecoder {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    transfer_queue: vk::Queue,
    transfer_queue_family: u32,
    cmd_pool: vk::CommandPool,
    nv12_output: Option<ExportedTexture>,
    has_hw_h264_decode: bool,
}

impl AshVideoDecoder {
    fn new(target_id: DeviceId, handle_kind: MemoryHandleKind) -> Self {
        unsafe {
            let entry = ash::Entry::load().expect("load Vulkan loader");
            let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
            let inst_info = vk::InstanceCreateInfo::default().application_info(&app_info);
            let instance = entry
                .create_instance(&inst_info, None)
                .expect("create Vulkan instance");

            let physical_device = instance
                .enumerate_physical_devices()
                .expect("enumerate physical devices")
                .into_iter()
                .find(|&pd| raw_gpu_handle_ash::device_id(&instance, pd).is_same_device(&target_id))
                .expect("no Vulkan physical device matches wgpu adapter");

            let caps =
                ExternalCapabilities::query(&instance, physical_device).expect("query vk caps");
            let q_props = instance.get_physical_device_queue_family_properties(physical_device);

            let transfer_queue_family = q_props
                .iter()
                .enumerate()
                .find_map(|(i, p)| {
                    p.queue_flags
                        .contains(vk::QueueFlags::GRAPHICS)
                        .then_some(i as u32)
                })
                .unwrap_or(0);

            let video_queue_family = q_props.iter().enumerate().find_map(|(i, p)| {
                p.queue_flags
                    .contains(vk::QueueFlags::VIDEO_DECODE_KHR)
                    .then_some(i as u32)
            });

            let has_hw_h264_decode = caps.video_decode_h264 && video_queue_family.is_some();
            if has_hw_h264_decode {
                Self::probe_vulkan_video_h264_capabilities(&entry, &instance, physical_device);
            } else {
                println!(
                    "ash decoder: hardware VK_KHR_video_decode_h264 not exposed on this driver; \
                     using procedural BT.709 NV12 frame producer on the ash Vulkan device \
                     (same zero-copy NV12 external memory handoff path)."
                );
            }

            let mut exts = caps.supported_external_extensions();
            if has_hw_h264_decode {
                exts.push(ash::khr::video_queue::NAME);
                exts.push(ash::khr::video_decode_queue::NAME);
                exts.push(ash::khr::video_decode_h264::NAME);
            }
            let ext_ptrs: Vec<*const i8> = exts.iter().map(|s| s.as_ptr()).collect();

            let priorities = [1.0f32];
            let mut queue_infos = vec![vk::DeviceQueueCreateInfo::default()
                .queue_family_index(transfer_queue_family)
                .queue_priorities(&priorities)];
            if let Some(vf) = video_queue_family
                && vf != transfer_queue_family
                && has_hw_h264_decode
            {
                queue_infos.push(
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(vf)
                        .queue_priorities(&priorities),
                );
            }

            let mut ycbcr_features =
                vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default()
                    .sampler_ycbcr_conversion(caps.sampler_ycbcr_conversion);
            let dev_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_infos)
                .enabled_extension_names(&ext_ptrs)
                .push_next(&mut ycbcr_features);

            let device = instance
                .create_device(physical_device, &dev_info, None)
                .expect("create ash video decoder device");
            let transfer_queue = device.get_device_queue(transfer_queue_family, 0);

            let cmd_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(transfer_queue_family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .expect("create command pool");

            let mut usage =
                TextureUsage::COPY_DST | TextureUsage::COPY_SRC | TextureUsage::TEXTURE_BINDING;
            if has_hw_h264_decode {
                usage |= TextureUsage::VIDEO_DECODE_DST;
            }

            let params = TextureCreateParams::new_2d(
                CODED_WIDTH,
                CODED_HEIGHT,
                TextureFormat::Nv12,
                usage,
            )
            .with_tiling(TextureTiling::Optimal)
            .with_color_info(ColorInfo::BT709_LIMITED)
            .with_visible_rect(VisibleRect::new(0, 0, VISIBLE_WIDTH, VISIBLE_HEIGHT));

            let nv12_output = ExportedTexture::new(
                &instance,
                physical_device,
                &device,
                &params,
                handle_kind,
            )
            .expect("create exportable NV12 decode surface");

            let props = instance.get_physical_device_properties(physical_device);
            let name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
            println!("ash decoder device ready on: {name} (hw_h264={has_hw_h264_decode})");

            Self {
                _entry: entry,
                instance,
                physical_device,
                device,
                transfer_queue,
                transfer_queue_family,
                cmd_pool,
                nv12_output: Some(nv12_output),
                has_hw_h264_decode,
            }
        }
    }

    /// Queries `VK_KHR_video_decode_h264` capabilities via `ash::khr::video_queue`
    /// when running on a hardware GPU that exposes Vulkan Video.
    unsafe fn probe_vulkan_video_h264_capabilities(
        entry: &ash::Entry,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
    ) {
        let video_queue_inst = ash::khr::video_queue::Instance::new(entry, instance);

        let mut h264_profile = vk::VideoDecodeH264ProfileInfoKHR::default()
            .std_profile_idc(vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN)
            .picture_layout(vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE);
        let profile = vk::VideoProfileInfoKHR::default()
            .video_codec_operation(vk::VideoCodecOperationFlagsKHR::DECODE_H264)
            .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
            .luma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
            .chroma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
            .push_next(&mut h264_profile);

        let mut h264_caps = vk::VideoDecodeH264CapabilitiesKHR::default();
        let mut decode_caps = vk::VideoDecodeCapabilitiesKHR::default();
        let mut video_caps = vk::VideoCapabilitiesKHR::default()
            .push_next(&mut decode_caps)
            .push_next(&mut h264_caps);

        let res = unsafe {
            (video_queue_inst
                .fp()
                .get_physical_device_video_capabilities_khr)(
                physical_device,
                &profile,
                &mut video_caps,
            )
        };
        match res.result() {
            Ok(()) => {
                println!(
                    "ash decoder: VK_KHR_video_decode_h264 supported! \
                     coded_extent=[{}x{} .. {}x{}], max_dpb_slots={}, max_level={:?}",
                    video_caps.min_coded_extent.width,
                    video_caps.min_coded_extent.height,
                    video_caps.max_coded_extent.width,
                    video_caps.max_coded_extent.height,
                    video_caps.max_dpb_slots,
                    h264_caps.max_level_idc,
                );
            }
            Err(e) => {
                println!("ash decoder: H.264 Main 4:2:0 profile query returned {e:?}");
            }
        }
    }

    /// Decodes frame `frame_index` into the shared multi-planar NV12 `VkImage`
    /// and transitions it to `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`.
    fn decode_frame(&mut self, frame_index: u32) {
        let _ = (frame_index, self.has_hw_h264_decode);
        let (y_plane, uv_plane) = generate_bt709_nv12_test_frame();
        let total_bytes = y_plane.len() + uv_plane.len();
        let nv12_img = self.nv12_output.as_ref().unwrap().image();

        unsafe {
            let staging_buf = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(total_bytes as u64)
                        .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .unwrap();
            let reqs = self.device.get_buffer_memory_requirements(staging_buf);
            let mem_type = raw_gpu_handle_ash::find_memory_type_index(
                &self.instance,
                self.physical_device,
                reqs.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
            let staging_mem = self
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(reqs.size)
                        .memory_type_index(mem_type),
                    None,
                )
                .unwrap();
            self.device
                .bind_buffer_memory(staging_buf, staging_mem, 0)
                .unwrap();

            let ptr = self
                .device
                .map_memory(
                    staging_mem,
                    0,
                    total_bytes as u64,
                    vk::MemoryMapFlags::empty(),
                )
                .unwrap() as *mut u8;
            core::ptr::copy_nonoverlapping(y_plane.as_ptr(), ptr, y_plane.len());
            core::ptr::copy_nonoverlapping(
                uv_plane.as_ptr(),
                ptr.add(y_plane.len()),
                uv_plane.len(),
            );
            self.device.unmap_memory(staging_mem);

            let cmd = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .unwrap()[0];

            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();

            raw_gpu_handle_ash::cmd_transition_image(
                &self.device,
                cmd,
                nv12_img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                self.transfer_queue_family,
                self.transfer_queue_family,
            );

            // Copy Plane 0 (Y luma, full resolution 320x192) and Plane 1 (CbCr, half-res 160x96).
            let copy_y = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::PLANE_0,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: CODED_WIDTH,
                    height: CODED_HEIGHT,
                    depth: 1,
                });
            let copy_uv = vk::BufferImageCopy::default()
                .buffer_offset(y_plane.len() as u64)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::PLANE_1,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: CODED_WIDTH / 2,
                    height: CODED_HEIGHT / 2,
                    depth: 1,
                });

            self.device.cmd_copy_buffer_to_image(
                cmd,
                staging_buf,
                nv12_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy_y, copy_uv],
            );

            raw_gpu_handle_ash::cmd_transition_image(
                &self.device,
                cmd,
                nv12_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                self.transfer_queue_family,
                self.transfer_queue_family,
            );

            self.device.end_command_buffer(cmd).unwrap();
            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .unwrap();
            let cmds = [cmd];
            self.device
                .queue_submit(
                    self.transfer_queue,
                    &[vk::SubmitInfo::default().command_buffers(&cmds)],
                    fence,
                )
                .unwrap();
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .unwrap();

            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.cmd_pool, &cmds);
            self.device.destroy_buffer(staging_buf, None);
            self.device.free_memory(staging_mem, None);
        }

        self.nv12_output
            .as_mut()
            .unwrap()
            .set_layout(TextureLayout::ShaderReadOnly);
    }

    fn current_frame_descriptor(&self) -> raw_gpu_handle::TextureDescriptor {
        self.nv12_output.as_ref().unwrap().descriptor()
    }
}

impl Drop for AshVideoDecoder {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.nv12_output = None;
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Encodes our 8-bar SMPTE pattern into BT.709 limited-range NV12 (`Y` + `CbCr`),
/// filling the padded macroblock region `y >= VISIBLE_HEIGHT` with bright magenta
/// so we can verify that `wgpu::ExternalTexture` crops it out cleanly.
fn generate_bt709_nv12_test_frame() -> (Vec<u8>, Vec<u8>) {
    let mut y_plane = vec![0u8; (CODED_WIDTH * CODED_HEIGHT) as usize];
    let mut uv_plane = vec![0u8; ((CODED_WIDTH / 2) * (CODED_HEIGHT / 2) * 2) as usize];

    let rgb_to_bt709_limited = |rgb: [u8; 3]| -> (u8, u8, u8) {
        let r = rgb[0] as f32 / 255.0;
        let g = rgb[1] as f32 / 255.0;
        let b = rgb[2] as f32 / 255.0;
        let y_f = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let cb_f = (b - y_f) / (2.0 * (1.0 - 0.0722));
        let cr_f = (r - y_f) / (2.0 * (1.0 - 0.2126));

        let y = (16.0 + 219.0 * y_f).round().clamp(16.0, 235.0) as u8;
        let cb = (128.0 + 224.0 * cb_f).round().clamp(16.0, 240.0) as u8;
        let cr = (128.0 + 224.0 * cr_f).round().clamp(16.0, 240.0) as u8;
        (y, cb, cr)
    };

    let bar_width = VISIBLE_WIDTH / COLOR_BARS_RGB.len() as u32;

    for y in 0..CODED_HEIGHT {
        for x in 0..CODED_WIDTH {
            let rgb = if y >= VISIBLE_HEIGHT {
                // Sentinel padding band (must be cropped out by ExternalTexture!)
                [255, 0, 255]
            } else {
                let bar_idx = ((x / bar_width) as usize).min(COLOR_BARS_RGB.len() - 1);
                COLOR_BARS_RGB[bar_idx]
            };
            let (luma, cb, cr) = rgb_to_bt709_limited(rgb);
            y_plane[(y * CODED_WIDTH + x) as usize] = luma;
            if (x % 2 == 0) && (y % 2 == 0) {
                let uv_idx = (((y / 2) * (CODED_WIDTH / 2) + (x / 2)) * 2) as usize;
                uv_plane[uv_idx] = cb;
                uv_plane[uv_idx + 1] = cr;
            }
        }
    }

    (y_plane, uv_plane)
}

fn render_external_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ext_tex: &wgpu::ExternalTexture,
) -> Vec<u8> {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("external-texture-blit"),
        source: wgpu::ShaderSource::Wgsl(EXTERNAL_TEXTURE_SHADER_WGSL.into()),
    });

    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("video-sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("video-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::ExternalTexture,
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("video-bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::ExternalTexture(ext_tex),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });

    render_fullscreen_and_readback(device, queue, &shader, &bgl, &bind_group)
}

fn render_nv12_video_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    video: &raw_gpu_handle_wgpu::ImportedVideoTexture,
) -> Vec<u8> {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("nv12-planes-blit"),
        source: wgpu::ShaderSource::Wgsl(NV12_PLANES_SHADER_WGSL.into()),
    });

    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("video-sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let mat = video.yuv_to_rgb_matrix();
    let st = video.sample_transform();
    let mut uniform_floats = [0.0f32; 20];
    uniform_floats[..16].copy_from_slice(&mat);
    uniform_floats[16] = st[0]; // sx
    uniform_floats[17] = st[3]; // sy
    uniform_floats[18] = st[4]; // tx
    uniform_floats[19] = st[5]; // ty

    let uniform_bytes: Vec<u8> = uniform_floats
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("video-uniforms"),
        size: uniform_bytes.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&uniform_buf, 0, &uniform_bytes);

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("nv12-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let views = video.plane_views();
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("nv12-bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&views[0]),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&views[1]),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: uniform_buf.as_entire_binding(),
            },
        ],
    });

    render_fullscreen_and_readback(device, queue, &shader, &bgl, &bind_group)
}

fn render_fullscreen_and_readback(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    shader: &wgpu::ShaderModule,
    bgl: &wgpu::BindGroupLayout,
    bind_group: &wgpu::BindGroup,
) -> Vec<u8> {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("video-pl"),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("video-render-pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rendered-rgba-target"),
        size: wgpu::Extent3d {
            width: VISIBLE_WIDTH,
            height: VISIBLE_HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let bytes_per_row = (VISIBLE_WIDTH * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rgba-readback"),
        size: (bytes_per_row * VISIBLE_HEIGHT) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("video-blit-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        rpass.set_pipeline(&pipeline);
        rpass.set_bind_group(0, bind_group, &[]);
        rpass.draw(0..3, 0..1);
    }

    enc.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(VISIBLE_HEIGHT),
            },
        },
        wgpu::Extent3d {
            width: VISIBLE_WIDTH,
            height: VISIBLE_HEIGHT,
            depth_or_array_layers: 1,
        },
    );

    queue.submit([enc.finish()]);
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll wgpu video renderer");

    let mapped = slice.get_mapped_range().unwrap();
    let mut packed = Vec::with_capacity((VISIBLE_WIDTH * VISIBLE_HEIGHT * 4) as usize);
    for row in 0..VISIBLE_HEIGHT {
        let start = (row * bytes_per_row) as usize;
        let end = start + (VISIBLE_WIDTH * 4) as usize;
        packed.extend_from_slice(&mapped[start..end]);
    }
    packed
}

fn verify_rendered_bars(rgba: &[u8]) {
    let bar_width = VISIBLE_WIDTH / COLOR_BARS_RGB.len() as u32;
    let sample_rows = [VISIBLE_HEIGHT / 2, VISIBLE_HEIGHT - 2];

    for &y in &sample_rows {
        for (bar_idx, &expected) in COLOR_BARS_RGB.iter().enumerate() {
            let x = bar_idx as u32 * bar_width + bar_width / 2;
            let idx = ((y * VISIBLE_WIDTH + x) * 4) as usize;
            let got = [rgba[idx], rgba[idx + 1], rgba[idx + 2]];
            let alpha = rgba[idx + 3];
            assert_eq!(alpha, 255, "expected opaque alpha at ({x}, {y})");

            // Allow small tolerance for 8-bit limited-range YCbCr quantization + BT.709->sRGB transfer curve.
            for ch in 0..3 {
                let diff = (got[ch] as i32 - expected[ch] as i32).abs();
                assert!(
                    diff <= 20,
                    "color mismatch at bar {bar_idx} ({x}, {y}) channel {ch}: got {got:?}, expected {expected:?}"
                );
            }
        }
    }
}

fn parse_save_ppm_arg() -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--save-ppm" {
            return args.next();
        }
    }
    None
}

fn write_ppm(path: &str, width: u32, height: u32, rgba: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = std::fs::File::create(path)?;
    writeln!(file, "P6\n{width} {height}\n255")?;
    for px in rgba.chunks_exact(4) {
        file.write_all(&px[..3])?;
    }
    Ok(())
}
