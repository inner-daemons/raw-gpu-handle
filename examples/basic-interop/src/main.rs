//! End-to-end demonstration of cross-device and cross-API GPU sharing with
//! `raw-gpu-handle`:
//!
//! 1. `wgpu` Device A -> `wgpu` Device B shared buffer (`OpaqueFd` / `Win32OpaqueNt` / `D3D12ResourceNt`).
//! 2. Standalone `ash` Vulkan device -> `wgpu` shared RGBA texture (preserving layout & pixel data).
//! 3. Standalone `ash` Vulkan device -> `wgpu` Linux DMA-BUF texture (when supported).
//! 4. Timeline semaphore synchronization across `ash` and `wgpu` (when supported).

use ash::vk;
use raw_gpu_handle::{
    DRM_FORMAT_MOD_LINEAR, DeviceId, MemoryHandleKind, SyncKind, TextureFormat, TextureLayout,
    TextureTiling, TextureUsage,
};
use raw_gpu_handle_ash::{ExportedTexture, ExternalCapabilities, TextureCreateParams};
use std::ffi::CStr;

fn main() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });

    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    let (adapter, caps) = adapters
        .iter()
        .find_map(|a| {
            let c = raw_gpu_handle_wgpu::adapter_capabilities(a);
            c.supports_external_memory().then_some((a, c))
        })
        .expect("no wgpu adapter supports external memory");

    println!(
        "Selected adapter: {} ({:?})",
        adapter.get_info().name,
        adapter.get_info().backend
    );
    println!("  device_id: {:?}", caps.device_id);
    println!("  supports_dmabuf: {}", caps.supports_dmabuf());
    println!(
        "  supports_external_semaphore: {}",
        caps.supports_external_semaphore()
    );
    println!("  supports_nv12: {}", caps.supports_nv12);
    println!(
        "  supports_external_texture: {}",
        caps.supports_external_texture
    );

    let handle_kind = caps
        .preferred_memory_handle_kind()
        .expect("preferred memory handle kind");

    // -------------------------------------------------------------------------
    // 1. wgpu Device A -> wgpu Device B shared buffer
    // -------------------------------------------------------------------------
    println!("\n[1/4] Testing wgpu <-> wgpu shared buffer ({handle_kind:?})...");
    test_wgpu_to_wgpu_buffer(adapter, handle_kind);
    println!("  PASS: buffer bytes verified across two independent wgpu::Devices!");

    // -------------------------------------------------------------------------
    // 2. Standalone ash Vulkan device -> wgpu shared RGBA texture
    // -------------------------------------------------------------------------
    if adapter.get_info().backend == wgpu::Backend::Vulkan {
        let target_id = caps.device_id.expect("Vulkan adapter has DeviceId");
        println!("\n[2/4] Testing ash -> wgpu shared RGBA texture ({handle_kind:?})...");
        test_ash_to_wgpu_texture(adapter, target_id, handle_kind, TextureTiling::Optimal);
        println!("  PASS: RGBA texture pixels verified from ash -> wgpu!");

        // ---------------------------------------------------------------------
        // 3. Linux DMA-BUF texture (ash -> wgpu)
        // ---------------------------------------------------------------------
        if caps.supports_dmabuf_export() {
            let tiling = if caps.vulkan.is_some_and(|v| v.drm_format_modifier) {
                TextureTiling::DrmModifier(DRM_FORMAT_MOD_LINEAR)
            } else {
                TextureTiling::Linear
            };
            println!(
                "\n[3/4] Testing ash -> wgpu Linux DMA-BUF texture (tiling: {tiling:?})..."
            );
            test_ash_to_wgpu_texture(adapter, target_id, MemoryHandleKind::DmaBufFd, tiling);
            println!("  PASS: DMA-BUF texture pixels verified from ash -> wgpu!");
        } else {
            println!(
                "\n[3/4] Skipping DMA-BUF export test (driver reports dmabuf_import={}, dmabuf_export=false — e.g. software Lavapipe without DRM render node).",
                caps.supports_dmabuf_import()
            );
        }

        // ---------------------------------------------------------------------
        // 4. Timeline semaphore synchronization (ash -> wgpu)
        // ---------------------------------------------------------------------
        if let Some(sync_kind) = caps.preferred_sync_handle_kind() {
            if caps.vulkan.is_some_and(|v| v.timeline_semaphore) {
                println!(
                    "\n[4/4] Testing ash -> wgpu external timeline semaphore ({sync_kind:?})..."
                );
                test_ash_to_wgpu_timeline_semaphore(adapter, target_id, sync_kind);
                println!("  PASS: timeline semaphore counter synchronized across ash & wgpu!");
            }
        } else {
            println!("\n[4/4] Skipping external semaphore test (driver does not advertise external semaphore extension).");
        }
    } else {
        println!("\n[2-4/4] Non-Vulkan backend ({:?}); skipping ash-specific tests.", adapter.get_info().backend);
    }

    println!("\nAll basic-interop checks completed successfully!");
}

fn test_wgpu_to_wgpu_buffer(adapter: &wgpu::Adapter, handle_kind: MemoryHandleKind) {
    let (dev_a, queue_a) =
        raw_gpu_handle_wgpu::create_device(adapter, &wgpu::DeviceDescriptor::default())
            .expect("create producer wgpu device");
    let (dev_b, queue_b) =
        raw_gpu_handle_wgpu::create_device(adapter, &wgpu::DeviceDescriptor::default())
            .expect("create consumer wgpu device");

    let payload: [u8; 64] = core::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(13));

    let exported = raw_gpu_handle_wgpu::create_exportable_buffer(
        &dev_a,
        &wgpu::BufferDescriptor {
            label: Some("shared-buffer-producer"),
            size: payload.len() as u64,
            usage: wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        },
        handle_kind,
    )
    .expect("create exportable buffer on device A");

    // Upload payload on Device A and wait for completion.
    queue_a.write_buffer(exported.buffer(), 0, &payload);
    queue_a.submit([]);
    dev_a
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll device A");

    // Import into Device B and read back via a mappable staging buffer.
    let imported = unsafe {
        raw_gpu_handle_wgpu::import_buffer(
            &dev_b,
            &exported.descriptor(),
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::STORAGE,
            Some("shared-buffer-consumer"),
        )
    }
    .expect("import buffer on device B");

    let readback = dev_b.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback-staging"),
        size: payload.len() as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = dev_b.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_buffer_to_buffer(&imported, 0, &readback, 0, payload.len() as u64);
    queue_b.submit([enc.finish()]);

    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    dev_b
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll device B");

    let got = slice.get_mapped_range().unwrap();
    assert_eq!(&got[..], &payload[..]);
}

struct SimpleAshContext {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    queue_family: u32,
    cmd_pool: vk::CommandPool,
}

impl SimpleAshContext {
    fn new_matching(target_id: DeviceId) -> Self {
        unsafe {
            let entry = ash::Entry::load().expect("load Vulkan loader");
            let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
            let inst_info = vk::InstanceCreateInfo::default().application_info(&app_info);
            let instance = entry
                .create_instance(&inst_info, None)
                .expect("create Vulkan instance");

            let phys_devices = instance
                .enumerate_physical_devices()
                .expect("enumerate physical devices");
            let physical_device = phys_devices
                .into_iter()
                .find(|&pd| raw_gpu_handle_ash::device_id(&instance, pd).is_same_device(&target_id))
                .expect("no Vulkan physical device matching wgpu adapter");

            let caps =
                ExternalCapabilities::query(&instance, physical_device).expect("query vk caps");
            let ext_names = caps.supported_external_extensions();
            let ext_ptrs: Vec<*const i8> = ext_names.iter().map(|s| s.as_ptr()).collect();

            let q_props = instance.get_physical_device_queue_family_properties(physical_device);
            let queue_family = q_props
                .iter()
                .enumerate()
                .find_map(|(i, p)| {
                    p.queue_flags
                        .contains(vk::QueueFlags::GRAPHICS)
                        .then_some(i as u32)
                })
                .unwrap_or(0);

            let priorities = [1.0f32];
            let q_info = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&priorities)];

            let mut vk12_features = vk::PhysicalDeviceVulkan12Features::default()
                .timeline_semaphore(caps.timeline_semaphore);
            let mut dev_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&q_info)
                .enabled_extension_names(&ext_ptrs);
            if caps.api_version >= vk::API_VERSION_1_2 {
                dev_info = dev_info.push_next(&mut vk12_features);
            }

            let device = instance
                .create_device(physical_device, &dev_info, None)
                .expect("create ash device");
            let queue = device.get_device_queue(queue_family, 0);

            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let cmd_pool = device
                .create_command_pool(&pool_info, None)
                .expect("create command pool");

            let props = instance.get_physical_device_properties(physical_device);
            let dev_name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
            println!("  ash Vulkan device matched: {dev_name}");

            Self {
                _entry: entry,
                instance,
                physical_device,
                device,
                queue,
                queue_family,
                cmd_pool,
            }
        }
    }
}

impl Drop for SimpleAshContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn test_ash_to_wgpu_texture(
    adapter: &wgpu::Adapter,
    target_id: DeviceId,
    handle_kind: MemoryHandleKind,
    tiling: TextureTiling,
) {
    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 64;

    let ash_ctx = SimpleAshContext::new_matching(target_id);

    // Prepare a deterministic 64x64 RGBA8 pattern.
    let mut pixels = vec![0u8; (WIDTH * HEIGHT * 4) as usize];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let idx = ((y * WIDTH + x) * 4) as usize;
            pixels[idx] = (x * 4) as u8;
            pixels[idx + 1] = (y * 4) as u8;
            pixels[idx + 2] = ((x + y) * 2) as u8;
            pixels[idx + 3] = 255;
        }
    }

    let params = TextureCreateParams::new_2d(
        WIDTH,
        HEIGHT,
        TextureFormat::Rgba8Unorm,
        TextureUsage::COPY_DST | TextureUsage::COPY_SRC | TextureUsage::TEXTURE_BINDING,
    )
    .with_tiling(tiling);

    let mut exported_tex = unsafe {
        ExportedTexture::new(
            &ash_ctx.instance,
            ash_ctx.physical_device,
            &ash_ctx.device,
            &params,
            handle_kind,
        )
    }
    .expect("create exportable ash texture");

    // Upload pixels on the ash device using a host-visible staging buffer.
    unsafe {
        let staging_info = vk::BufferCreateInfo::default()
            .size(pixels.len() as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let staging_buf = ash_ctx.device.create_buffer(&staging_info, None).unwrap();
        let reqs = ash_ctx.device.get_buffer_memory_requirements(staging_buf);
        let mem_type = raw_gpu_handle_ash::find_memory_type_index(
            &ash_ctx.instance,
            ash_ctx.physical_device,
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .unwrap();
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_type);
        let staging_mem = ash_ctx.device.allocate_memory(&alloc, None).unwrap();
        ash_ctx
            .device
            .bind_buffer_memory(staging_buf, staging_mem, 0)
            .unwrap();
        let ptr = ash_ctx
            .device
            .map_memory(staging_mem, 0, pixels.len() as u64, vk::MemoryMapFlags::empty())
            .unwrap() as *mut u8;
        core::ptr::copy_nonoverlapping(pixels.as_ptr(), ptr, pixels.len());
        ash_ctx.device.unmap_memory(staging_mem);

        let cmd = ash_ctx
            .device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(ash_ctx.cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .unwrap()[0];

        ash_ctx
            .device
            .begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();

        raw_gpu_handle_ash::cmd_transition_image(
            &ash_ctx.device,
            cmd,
            exported_tex.image(),
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            ash_ctx.queue_family,
            ash_ctx.queue_family,
        );

        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: WIDTH,
                height: HEIGHT,
                depth: 1,
            });
        ash_ctx.device.cmd_copy_buffer_to_image(
            cmd,
            staging_buf,
            exported_tex.image(),
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );

        raw_gpu_handle_ash::cmd_transition_image(
            &ash_ctx.device,
            cmd,
            exported_tex.image(),
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            ash_ctx.queue_family,
            ash_ctx.queue_family,
        );

        ash_ctx.device.end_command_buffer(cmd).unwrap();
        let fence = ash_ctx
            .device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        let cmds = [cmd];
        ash_ctx
            .device
            .queue_submit(
                ash_ctx.queue,
                &[vk::SubmitInfo::default().command_buffers(&cmds)],
                fence,
            )
            .unwrap();
        ash_ctx
            .device
            .wait_for_fences(&[fence], true, u64::MAX)
            .unwrap();

        ash_ctx.device.destroy_fence(fence, None);
        ash_ctx.device.free_command_buffers(ash_ctx.cmd_pool, &cmds);
        ash_ctx.device.destroy_buffer(staging_buf, None);
        ash_ctx.device.free_memory(staging_mem, None);
    }

    // Record the exact layout before handing the descriptor to wgpu.
    exported_tex.set_layout(TextureLayout::ShaderReadOnly);

    // Import into wgpu and copy back to CPU to verify every pixel!
    let (wgpu_dev, wgpu_queue) =
        raw_gpu_handle_wgpu::create_device(adapter, &wgpu::DeviceDescriptor::default())
            .expect("create wgpu device");

    let imported_tex = unsafe {
        raw_gpu_handle_wgpu::import_texture(
            &wgpu_dev,
            &exported_tex.descriptor(),
            wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING,
            Some("imported-from-ash"),
        )
    }
    .expect("import texture into wgpu");

    // 64 * 4 = 256 bytes per row (already aligned to COPY_BYTES_PER_ROW_ALIGNMENT = 256).
    let readback = wgpu_dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tex-readback"),
        size: pixels.len() as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = wgpu_dev.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_texture_to_buffer(
        imported_tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(WIDTH * 4),
                rows_per_image: Some(HEIGHT),
            },
        },
        wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
    );
    wgpu_queue.submit([enc.finish()]);

    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    wgpu_dev
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll wgpu device");

    let got = slice.get_mapped_range().unwrap();
    assert_eq!(&got[..], &pixels[..]);
}

fn test_ash_to_wgpu_timeline_semaphore(
    adapter: &wgpu::Adapter,
    target_id: DeviceId,
    sync_kind: raw_gpu_handle::SyncHandleKind,
) {
    let ash_ctx = SimpleAshContext::new_matching(target_id);
    let (wgpu_dev, _) =
        raw_gpu_handle_wgpu::create_device(adapter, &wgpu::DeviceDescriptor::default())
            .expect("create wgpu device");

    let exported_sem = unsafe {
        raw_gpu_handle_ash::ExportedSemaphore::new(
            &ash_ctx.instance,
            ash_ctx.physical_device,
            &ash_ctx.device,
            SyncKind::Timeline { initial_value: 0 },
            sync_kind,
        )
    }
    .expect("create exportable ash timeline semaphore");

    let imported_sem = unsafe {
        raw_gpu_handle_wgpu::ExternalSemaphore::import(&wgpu_dev, &exported_sem.descriptor())
    }
    .expect("import timeline semaphore into wgpu");

    exported_sem.signal_host(1).expect("signal from ash");
    imported_sem
        .wait_host(1, 5_000_000_000)
        .expect("wait on wgpu");
    assert_eq!(imported_sem.counter_value().unwrap(), 1);

    imported_sem
        .signal_on_queue(&wgpu_dev, 2)
        .expect("signal from wgpu queue");
    exported_sem
        .wait_host(2, 5_000_000_000)
        .expect("wait on ash");
    assert_eq!(exported_sem.counter_value().unwrap(), 2);
}
