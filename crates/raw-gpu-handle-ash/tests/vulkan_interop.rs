//! Integration tests for `raw-gpu-handle-ash` across two independent Vulkan
//! logical devices on the same physical GPU (works on Mesa Lavapipe and real
//! Vulkan GPUs).

use ash::vk;
use raw_gpu_handle::{
    BufferUsage, DRM_FORMAT_MOD_LINEAR, DeviceId, MemoryHandleKind, TextureFormat, TextureTiling,
    TextureUsage,
};
use raw_gpu_handle_ash::{
    Error, ExportedBuffer, ExportedTexture, ExternalCapabilities, ImportedBuffer, ImportedTexture,
    TextureCreateParams,
};

struct VkCtx {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    caps: ExternalCapabilities,
}

impl VkCtx {
    fn new() -> Option<Self> {
        unsafe {
            let entry = ash::Entry::load().ok()?;
            let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app_info),
                    None,
                )
                .ok()?;

            let phys_devices = instance.enumerate_physical_devices().ok()?;
            let (physical_device, caps) = phys_devices.into_iter().find_map(|pd| {
                let c = ExternalCapabilities::query(&instance, pd).ok()?;
                c.supports_external_memory().then_some((pd, c))
            })?;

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

            let ext_names = caps.supported_external_extensions();
            let ext_ptrs: Vec<*const i8> = ext_names.iter().map(|s| s.as_ptr()).collect();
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
                .ok()?;
            let queue = device.get_device_queue(queue_family, 0);
            let cmd_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(queue_family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .ok()?;

            Some(Self {
                _entry: entry,
                instance,
                physical_device,
                device,
                queue,
                cmd_pool,
                caps,
            })
        }
    }

    unsafe fn run_oneshot(&self, record: impl FnOnce(vk::CommandBuffer)) {
        unsafe {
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
            record(cmd);
            self.device.end_command_buffer(cmd).unwrap();
            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .unwrap();
            let cmds = [cmd];
            self.device
                .queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&cmds)],
                    fence,
                )
                .unwrap();
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .unwrap();
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.cmd_pool, &cmds);
        }
    }

    unsafe fn create_host_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> (vk::Buffer, vk::DeviceMemory) {
        unsafe {
            let buf = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(usage)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .unwrap();
            let reqs = self.device.get_buffer_memory_requirements(buf);
            let mem_type = raw_gpu_handle_ash::find_memory_type_index(
                &self.instance,
                self.physical_device,
                reqs.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
            let mem = self
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(reqs.size)
                        .memory_type_index(mem_type),
                    None,
                )
                .unwrap();
            self.device.bind_buffer_memory(buf, mem, 0).unwrap();
            (buf, mem)
        }
    }
}

impl Drop for VkCtx {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[test]
fn ash_buffer_roundtrip_across_two_devices() {
    let Some(producer) = VkCtx::new() else {
        eprintln!("Skipping Vulkan test: no external-memory-capable Vulkan driver");
        return;
    };
    let consumer = VkCtx::new().expect("second Vulkan context");
    let handle_kind = producer
        .caps
        .preferred_memory_handle_kind()
        .expect("preferred memory handle kind");

    let payload: [u8; 128] = core::array::from_fn(|i| (i as u8).wrapping_mul(3).wrapping_add(5));

    let exported = unsafe {
        ExportedBuffer::new(
            &producer.instance,
            producer.physical_device,
            &producer.device,
            payload.len() as u64,
            BufferUsage::COPY_SRC | BufferUsage::COPY_DST | BufferUsage::STORAGE,
            handle_kind,
        )
    }
    .expect("export buffer");

    // Upload payload on producer device.
    unsafe {
        let (src_buf, src_mem) =
            producer.create_host_buffer(payload.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC);
        let ptr = producer
            .device
            .map_memory(src_mem, 0, payload.len() as u64, vk::MemoryMapFlags::empty())
            .unwrap() as *mut u8;
        core::ptr::copy_nonoverlapping(payload.as_ptr(), ptr, payload.len());
        producer.device.unmap_memory(src_mem);

        producer.run_oneshot(|cmd| {
            let region = vk::BufferCopy::default().size(payload.len() as u64);
            producer
                .device
                .cmd_copy_buffer(cmd, src_buf, exported.buffer(), &[region]);
        });

        producer.device.destroy_buffer(src_buf, None);
        producer.device.free_memory(src_mem, None);
    }

    // Import into consumer device twice to verify FD duplication does not consume the exporter's FD!
    for _ in 0..2 {
        let imported = unsafe {
            ImportedBuffer::import(
                &consumer.instance,
                consumer.physical_device,
                &consumer.device,
                &exported.descriptor(),
                None,
            )
        }
        .expect("import buffer into consumer");

        unsafe {
            let (dst_buf, dst_mem) = consumer
                .create_host_buffer(payload.len() as u64, vk::BufferUsageFlags::TRANSFER_DST);
            consumer.run_oneshot(|cmd| {
                let region = vk::BufferCopy::default().size(payload.len() as u64);
                consumer
                    .device
                    .cmd_copy_buffer(cmd, imported.buffer(), dst_buf, &[region]);
            });

            let ptr = consumer
                .device
                .map_memory(dst_mem, 0, payload.len() as u64, vk::MemoryMapFlags::empty())
                .unwrap() as *const u8;
            let got = core::slice::from_raw_parts(ptr, payload.len()).to_vec();
            consumer.device.unmap_memory(dst_mem);

            consumer.device.destroy_buffer(dst_buf, None);
            consumer.device.free_memory(dst_mem, None);

            assert_eq!(got, payload);
        }
    }
}

#[test]
fn ash_incompatible_device_rejected() {
    let Some(ctx) = VkCtx::new() else {
        return;
    };
    let handle_kind = ctx.caps.preferred_memory_handle_kind().unwrap();
    let exported = unsafe {
        ExportedBuffer::new(
            &ctx.instance,
            ctx.physical_device,
            &ctx.device,
            64,
            BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            handle_kind,
        )
    }
    .unwrap();

    let mut bogus_desc = exported.descriptor();
    bogus_desc.memory.device_id = DeviceId::from_vulkan_uuids([0xFF; 16], [0xEE; 16]);

    let err = unsafe {
        ImportedBuffer::import(
            &ctx.instance,
            ctx.physical_device,
            &ctx.device,
            &bogus_desc,
            None,
        )
    }
    .unwrap_err();
    assert!(matches!(err, Error::IncompatibleDevice));
}

#[test]
fn ash_dmabuf_and_nv12_texture_export_import() {
    let Some(producer) = VkCtx::new() else {
        return;
    };
    let consumer = VkCtx::new().expect("second Vulkan context");
    let handle_kind = producer.caps.preferred_memory_handle_kind().unwrap();

    // Test NV12 multi-planar export & import.
    let nv12_params = TextureCreateParams::new_2d(
        64,
        64,
        TextureFormat::Nv12,
        TextureUsage::COPY_DST | TextureUsage::TEXTURE_BINDING,
    );
    let nv12_exp = unsafe {
        ExportedTexture::new(
            &producer.instance,
            producer.physical_device,
            &producer.device,
            &nv12_params,
            handle_kind,
        )
    }
    .expect("export NV12 texture");

    let nv12_imp = unsafe {
        ImportedTexture::import(
            &consumer.instance,
            consumer.physical_device,
            &consumer.device,
            &nv12_exp.descriptor(),
            None,
        )
    }
    .expect("import NV12 texture");
    assert_eq!(nv12_imp.descriptor().format, TextureFormat::Nv12);

    // Test DMA-BUF export & import when the driver reports EXPORTABLE DMA-BUF support.
    if producer.caps.external_memory_dmabuf_export {
        let tiling = if producer.caps.drm_format_modifier {
            TextureTiling::DrmModifier(DRM_FORMAT_MOD_LINEAR)
        } else {
            TextureTiling::Linear
        };
        let dma_params = TextureCreateParams::new_2d(
            32,
            32,
            TextureFormat::Rgba8Unorm,
            TextureUsage::COPY_SRC | TextureUsage::COPY_DST | TextureUsage::TEXTURE_BINDING,
        )
        .with_tiling(tiling);
        let dma_exp = unsafe {
            ExportedTexture::new(
                &producer.instance,
                producer.physical_device,
                &producer.device,
                &dma_params,
                MemoryHandleKind::DmaBufFd,
            )
        }
        .expect("export DMA-BUF texture");

        assert_eq!(dma_exp.descriptor().plane_count, 1);
        assert!(dma_exp.descriptor().planes[0].row_pitch >= 32 * 4);

        let dma_imp = unsafe {
            ImportedTexture::import(
                &consumer.instance,
                consumer.physical_device,
                &consumer.device,
                &dma_exp.descriptor(),
                None,
            )
        }
        .expect("import DMA-BUF texture");
        assert_eq!(dma_imp.descriptor().memory.handle.kind(), MemoryHandleKind::DmaBufFd);
    }
}
