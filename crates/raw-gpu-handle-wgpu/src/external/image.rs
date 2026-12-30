use super::{Api, Device, Error};
use ash::vk;
use raw_gpu_handle::{Import, vulkan::ImageTransfer};

impl Device<'_> {
    /// Acquire an external RGBA8 image and copy it on the GPU into a sampleable
    /// texture. Blocks until completion. The result owns independent storage.
    ///
    /// # Safety
    /// Use the queue belonging to this live device. Supply an authentic,
    /// exclusively transferred image matching the Vulkan RGBA8 profile, fully
    /// initialized and released to EXTERNAL in GENERAL with all work complete.
    /// Keep the device alive and exclude concurrent submissions or other queue access.
    pub unsafe fn copy_external_image(
        &self,
        queue: &wgpu::Queue,
        transfer: ImageTransfer,
    ) -> Result<wgpu::Texture, Error> {
        let desc = transfer.descriptor;
        let limit = self.0.limits().max_texture_dimension_2d;
        if desc.width == 0 || desc.height == 0 || desc.width > limit || desc.height > limit {
            return Err(Error::ImageSize);
        }
        let hal = unsafe { self.0.as_hal::<Api>() }.ok_or(Error::Unsupported)?;
        if !hal
            .enabled_device_extensions()
            .contains(&raw_gpu_handle_ash::EXTENSION)
        {
            return Err(Error::Unsupported);
        }
        let raw = hal.raw_device();
        let owner = unsafe {
            raw_gpu_handle_ash::Device::new(
                hal.shared_instance().raw_instance(),
                hal.raw_physical_device(),
                raw,
            )
        };
        let source = unsafe { owner.import(transfer)? };
        let size = wgpu::Extent3d {
            width: desc.width,
            height: desc.height,
            depth_or_array_layers: 1,
        };
        let texture = self.0.create_texture(&wgpu::TextureDescriptor {
            label: Some("external RGBA8 copy"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        // A partial write makes wgpu initialize the subresource and track it
        // as COPY_DST. Wrapping the source directly would lose its GENERAL
        // layout when wgpu transitions it from UNINITIALIZED.
        let mut encoder = self.0.create_command_encoder(&Default::default());
        let zero = self.0.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &zero,
                layout: Default::default(),
            },
            texture.as_image_copy(),
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let submission = queue.submit([encoder.finish()]);
        self.0
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(Error::Poll)?;
        {
            let dst = unsafe { texture.as_hal::<Api>() }.ok_or(Error::Unsupported)?;
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            let acquire = vk::ImageMemoryBarrier::default()
                .image(source.raw())
                .subresource_range(range)
                .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                .dst_queue_family_index(hal.queue_family_index())
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            let writes = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
            let layers = vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1);
            let region = vk::ImageCopy::default()
                .src_subresource(layers)
                .dst_subresource(layers)
                .extent(vk::Extent3D {
                    width: size.width,
                    height: size.height,
                    depth: 1,
                });
            // Leave the destination in the exact layout tracked by wgpu.
            // The pinned wgpu defers encoder recording until finish, so
            // mixing as_hal_mut and ordinary commands is unsupported here.
            unsafe {
                submit_copy(&hal, |cmd| {
                    raw.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                        Default::default(),
                        &[writes],
                        &[],
                        &[acquire],
                    );
                    raw.cmd_copy_image(
                        cmd,
                        source.raw(),
                        vk::ImageLayout::GENERAL,
                        dst.raw_handle(),
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                    );
                })
                .map_err(raw_gpu_handle_ash::Error::from)?;
            }
        }
        Ok(texture)
    }
}

// The caller owns exclusive queue access. The pool owns the command buffer
// and is destroyed on every exit after creation.
unsafe fn submit_copy(
    hal: &wgpu::hal::vulkan::Device,
    record: impl FnOnce(vk::CommandBuffer),
) -> Result<(), vk::Result> {
    struct Pool<'a>(&'a ash::Device, vk::CommandPool);
    impl Drop for Pool<'_> {
        fn drop(&mut self) {
            unsafe { self.0.destroy_command_pool(self.1, None) }
        }
    }
    let raw = hal.raw_device();
    unsafe {
        let pool = Pool(
            raw,
            raw.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(hal.queue_family_index()),
                None,
            )?,
        );
        let cmd = raw.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool.1)
                .command_buffer_count(1),
        )?[0];
        raw.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        record(cmd);
        raw.end_command_buffer(cmd)?;
        let queue = hal.raw_queue();
        raw.queue_submit(
            queue,
            &[vk::SubmitInfo::default().command_buffers(&[cmd])],
            vk::Fence::null(),
        )?;
        raw.queue_wait_idle(queue)
    }
}
