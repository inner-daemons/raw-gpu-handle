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
        let source = unsafe { self.import(transfer)? };
        let size = source.size();
        let texture = self.0.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let mut encoder = self.0.create_command_encoder(&Default::default());
        encoder.copy_texture_to_texture(source.as_image_copy(), texture.as_image_copy(), size);
        let submission_index = queue.submit([encoder.finish()]).ok_or(Error::Unsupported)?;
        self.0
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission_index),
                timeout: None,
            })
            .map_err(Error::Poll)?;
        Ok(texture)
    }

    /// Take ownership of an imported Vulkan image without copying pixels.
    /// This blocks for queue acquisition and transfers destruction to wgpu.
    ///
    /// # Safety
    /// The image must still be released to EXTERNAL in GENERAL, with valid
    /// contents, no aliases and no pending work. Exclude concurrent queue
    /// access and keep the device live throughout this operation.
    pub unsafe fn acquire_image(
        &self,
        source: raw_gpu_handle_ash::Image<'_>,
    ) -> Result<wgpu::Texture, Error> {
        let desc = source.descriptor();
        let limit = self.0.limits().max_texture_dimension_2d;
        if desc.width > limit || desc.height > limit {
            return Err(Error::ImageSize);
        }
        let hal = unsafe { self.0.as_hal::<Api>() }.ok_or(Error::Unsupported)?;
        let raw = hal.raw_device();
        if !source.is_imported() || source.device_handle() != raw.handle() {
            return Err(raw_gpu_handle_ash::Error::Incompatible.into());
        }
        let size = wgpu::Extent3d {
            width: desc.width,
            height: desc.height,
            depth_or_array_layers: 1,
        };
        let mut usage = wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
        let mut uses = wgpu::TextureUses::COPY_SRC | wgpu::TextureUses::COPY_DST;
        if desc.sampled {
            usage |= wgpu::TextureUsages::TEXTURE_BINDING;
            uses |= wgpu::TextureUses::RESOURCE;
        }
        let public = wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        };
        let native = wgpu::hal::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: public.dimension,
            format: public.format,
            usage: uses,
            memory_flags: wgpu::hal::MemoryFlags::empty(),
            view_formats: vec![],
            texture_binding_view_dimension: None,
        };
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
        let transition = vk::ImageMemoryBarrier::default()
            .image(source.raw())
            .subresource_range(range)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        unsafe {
            submit_native(&hal, |cmd| {
                for barrier in [acquire, transition] {
                    raw.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        Default::default(),
                        &[],
                        &[],
                        &[barrier],
                    );
                }
            })
            .map_err(raw_gpu_handle_ash::Error::from)?;
            // Pass both objects to HAL exactly once. COPY_SRC matches the
            // completed transition and cleared=true preserves the contents.
            let (image, memory) = source.into_raw();
            let texture = hal.texture_from_raw(
                image,
                &native,
                None,
                wgpu::hal::vulkan::TextureMemory::Dedicated(memory),
            );
            Ok(self.0.create_texture_from_hal::<Api>(
                texture,
                &public,
                wgpu::TextureUses::COPY_SRC,
                true,
            ))
        }
    }
}

impl Import<raw_gpu_handle::vulkan::Rgba8Image, raw_gpu_handle::vulkan::Opaque> for Device<'_> {
    type Resource = wgpu::Texture;
    type Error = Error;
    /// # Safety
    /// Supply an authentic, fully initialized, idle image released to EXTERNAL
    /// in GENERAL. Give wgpu exclusive ownership and serialize all queue access
    /// for the duration of this call. Keep the device live.
    unsafe fn import(&self, transfer: ImageTransfer) -> Result<wgpu::Texture, Error> {
        let hal = unsafe { self.0.as_hal::<Api>() }.ok_or(Error::Unsupported)?;
        if !hal
            .enabled_device_extensions()
            .contains(&raw_gpu_handle_ash::EXTENSION)
        {
            return Err(Error::Unsupported);
        }
        unsafe {
            let owner = raw_gpu_handle_ash::Device::new(
                hal.shared_instance().raw_instance(),
                hal.raw_physical_device(),
                hal.raw_device(),
            );
            self.acquire_image(owner.import(transfer)?)
        }
    }
}

// The caller owns exclusive queue access. The pool owns the command buffer
// and is destroyed on every exit after creation.
pub(super) unsafe fn submit_native(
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

impl Device<'_> {
    /// Snapshot a wgpu RGBA8Unorm texture into a dedicated sampleable Vulkan
    /// allocation. This makes one GPU copy, releases the new image to EXTERNAL
    /// in GENERAL and waits for completion. The original remains usable.
    ///
    /// # Safety
    /// The queue and fully initialized texture must belong to this live
    /// device. Exclude concurrent queue access, texture destruction and
    /// external access for the entire call.
    pub unsafe fn export_texture(
        &self,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
    ) -> Result<ImageTransfer, Error> {
        use raw_gpu_handle::Export;
        if texture.format() != wgpu::TextureFormat::Rgba8Unorm
            || texture.dimension() != wgpu::TextureDimension::D2
            || texture.depth_or_array_layers() != 1
            || texture.mip_level_count() != 1
            || texture.sample_count() != 1
            || !texture.usage().contains(wgpu::TextureUsages::COPY_SRC)
        {
            return Err(Error::TextureProfile);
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
        let output = owner.create_sampled_image(texture.width(), texture.height())?;
        // Ask wgpu to transition its own image. Do not change the source
        // layout behind the tracker's back during the native submission.
        let mut encoder = self.0.create_command_encoder(&Default::default());
        encoder.transition_resources(
            std::iter::empty(),
            std::iter::once(wgpu::TextureTransition {
                texture,
                selector: None,
                state: wgpu::TextureUses::COPY_SRC,
            }),
        );
        let index = queue.submit([encoder.finish()]).ok_or(Error::Unsupported)?;
        self.0
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            })
            .map_err(Error::Poll)?;
        let src = unsafe { texture.as_hal::<Api>() }.ok_or(Error::Unsupported)?;
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let base = vk::ImageMemoryBarrier::default()
            .image(output.raw())
            .subresource_range(range)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
        let prepare = base
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
        let transition = base
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ);
        let release = base
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .src_queue_family_index(hal.queue_family_index())
            .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL);
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let copy = vk::ImageCopy::default()
            .src_subresource(layers)
            .dst_subresource(layers)
            .extent(vk::Extent3D {
                width: texture.width(),
                height: texture.height(),
                depth: 1,
            });
        unsafe {
            submit_native(&hal, |cmd| {
                let barrier = |b| {
                    raw.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        Default::default(),
                        &[],
                        &[],
                        &[b],
                    )
                };
                barrier(prepare);
                raw.cmd_copy_image(
                    cmd,
                    src.raw_handle(),
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    output.raw(),
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[copy],
                );
                barrier(transition);
                barrier(release);
            })
            .map_err(raw_gpu_handle_ash::Error::from)?;
        }
        Ok(output.export()?)
    }
}
