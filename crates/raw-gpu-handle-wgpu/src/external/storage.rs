use super::{Api, Device, Error, image::submit_native};
use ash::vk;
use raw_gpu_handle::{
    Export, Import,
    vulkan::{Opaque, Storage, StorageTransfer},
};

impl Device<'_> {
    /// Snapshot a whole COPY_SRC buffer for use as a storage buffer.
    /// The original remains usable after this blocking GPU copy.
    ///
    /// # Safety
    /// The queue and fully initialized buffer must belong to this live
    /// device. Exclude concurrent submissions, mapping, destruction and
    /// external access throughout this operation.
    pub unsafe fn export_buffer(
        &self,
        queue: &wgpu::Queue,
        source: &wgpu::Buffer,
    ) -> Result<StorageTransfer, Error> {
        let size = source.size();
        if !source.usage().contains(wgpu::BufferUsages::COPY_SRC)
            || size == 0
            || !size.is_multiple_of(4)
        {
            return Err(Error::BufferProfile);
        }
        let hal = unsafe { self.0.as_hal::<Api>() }.ok_or(Error::Unsupported)?;
        let mut encoder = self.0.create_command_encoder(&Default::default());
        encoder.transition_resources(
            std::iter::once(wgpu::BufferTransition {
                buffer: source,
                state: wgpu::BufferUses::COPY_SRC,
            }),
            std::iter::empty(),
        );
        let index = queue.submit([encoder.finish()]).ok_or(Error::Unsupported)?;
        self.0
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            })
            .map_err(Error::Poll)?;
        let src = unsafe { source.as_hal::<Api>() }.ok_or(Error::Unsupported)?;
        self.with_ash(|device| {
            let dst = device.create_storage(size)?;
            let raw = hal.raw_device();
            let release = vk::BufferMemoryBarrier::default()
                .buffer(dst.buffer())
                .size(size)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .src_queue_family_index(hal.queue_family_index())
                .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL);
            unsafe {
                submit_native(&hal, |cmd| {
                    raw.cmd_copy_buffer(
                        cmd,
                        src.raw_handle(),
                        dst.buffer(),
                        &[vk::BufferCopy::default().size(size)],
                    );
                    raw.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        Default::default(),
                        &[],
                        &[release],
                        &[],
                    );
                })?;
            }
            dst.export()
        })?
        .map_err(Error::from)
    }
}

impl Import<Storage, Opaque> for Device<'_> {
    type Resource = wgpu::Buffer;
    type Error = Error;
    /// # Safety
    /// Supply an authentic, fully initialized storage allocation, idle and
    /// released to EXTERNAL. Transfer exclusive access to wgpu, keep the
    /// device live and exclude concurrent use of the queue during acquisition.
    unsafe fn import(&self, transfer: StorageTransfer) -> Result<wgpu::Buffer, Error> {
        let size = transfer.descriptor.0.region.length();
        let allocation_size = transfer.descriptor.0.memory.allocation_size;
        if size > self.0.limits().max_buffer_size {
            return Err(Error::TooLarge);
        }
        let hal = unsafe { self.0.as_hal::<Api>() }.ok_or(Error::Unsupported)?;
        let (buffer, memory) = self.with_ash(|device| unsafe {
            let owner = device.import(transfer)?;
            let acquire = vk::BufferMemoryBarrier::default()
                .buffer(owner.buffer())
                .size(size)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                .dst_queue_family_index(hal.queue_family_index());
            submit_native(&hal, |cmd| {
                hal.raw_device().cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    Default::default(),
                    &[],
                    &[acquire],
                    &[],
                )
            })?;
            Ok::<_, raw_gpu_handle_ash::Error>(owner.into_raw())
        })??;
        let desc = wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        };
        unsafe {
            let managed =
                wgpu::hal::vulkan::Buffer::from_raw_managed(buffer, memory, 0, allocation_size);
            Ok(self.0.create_buffer_from_hal::<Api>(managed, &desc))
        }
    }
}
