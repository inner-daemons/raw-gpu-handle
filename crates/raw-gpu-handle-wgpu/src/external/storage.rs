use super::{Api, Device, Error, queue::submit_native};
use ash::vk;
use raw_gpu_handle::{
    Export, Import,
    vulkan::{Opaque, Storage, StorageTransfer},
};

impl Device<'_> {
    /// Snapshot one COPY_SRC buffer. See [Self::export_buffers].
    ///
    /// # Safety
    /// The requirements of [Self::export_buffers] apply to this buffer.
    pub unsafe fn export_buffer(
        &self,
        queue: &wgpu::Queue,
        source: &wgpu::Buffer,
    ) -> Result<StorageTransfer, Error> {
        unsafe { self.export_buffers(queue, &[source]) }.map(|mut v| v.remove(0))
    }

    /// Snapshot whole COPY_SRC buffers in input order. One submission
    /// transitions the sources and one native submission copies and releases
    /// all storage allocations. Only the latter requires a host wait.
    ///
    /// # Safety
    /// The queue and fully initialized buffers must belong to this live
    /// device. Exclude concurrent submissions, mapping, destruction and
    /// external access throughout this operation.
    pub unsafe fn export_buffers(
        &self,
        queue: &wgpu::Queue,
        sources: &[&wgpu::Buffer],
    ) -> Result<Vec<StorageTransfer>, Error> {
        if sources.is_empty() {
            return Ok(vec![]);
        }
        if sources.iter().any(|b| {
            !b.usage().contains(wgpu::BufferUsages::COPY_SRC)
                || b.size() == 0
                || !b.size().is_multiple_of(4)
        }) {
            return Err(Error::BufferProfile);
        }
        let hal = unsafe { self.0.as_hal::<Api>() }.ok_or(Error::Unsupported)?;
        // All buffers on a device share a non-recursive destruction lock.
        // Borrow one guard at a time. The input references keep the owners
        // live and the caller excludes explicit destruction through the fence.
        let handles = sources
            .iter()
            .map(|b| unsafe {
                b.as_hal::<Api>()
                    .map(|guard| guard.raw_handle())
                    .ok_or(Error::Unsupported)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut encoder = self.0.create_command_encoder(&Default::default());
        encoder.transition_resources(
            sources.iter().map(|&buffer| wgpu::BufferTransition {
                buffer,
                state: wgpu::BufferUses::COPY_SRC,
            }),
            std::iter::empty(),
        );
        queue.submit([encoder.finish()]).ok_or(Error::Unsupported)?;
        self.with_ash(|device| {
            let outputs = sources
                .iter()
                .map(|b| device.create_storage(b.size()))
                .collect::<Result<Vec<_>, _>>()?;
            let raw = hal.raw_device();
            let releases = outputs
                .iter()
                .map(|dst| {
                    vk::BufferMemoryBarrier::default()
                        .buffer(dst.buffer())
                        .size(vk::WHOLE_SIZE)
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .src_queue_family_index(hal.queue_family_index())
                        .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                })
                .collect::<Vec<_>>();
            unsafe {
                submit_native(&hal, |cmd| {
                    for ((source, handle), dst) in sources.iter().zip(handles).zip(&outputs) {
                        raw.cmd_copy_buffer(
                            cmd,
                            handle,
                            dst.buffer(),
                            &[vk::BufferCopy::default().size(source.size())],
                        );
                    }
                    raw.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        Default::default(),
                        &[],
                        &releases,
                        &[],
                    );
                })?;
            }
            outputs
                .into_iter()
                .map(Export::export)
                .collect::<Result<Vec<_>, _>>()
        })?
        .map_err(Error::from)
    }

    /// Acquire a batch with a single native fence wait. Returns buffers in
    /// transfer order. On failure all transfers are consumed and cleaned up.
    ///
    /// # Safety
    /// Supply distinct authentic, fully initialized storage allocations, idle
    /// and released to EXTERNAL. Transfer exclusive access to wgpu, keep the
    /// device live and exclude concurrent use of the queue during acquisition.
    pub unsafe fn import_buffers(
        &self,
        transfers: Vec<StorageTransfer>,
    ) -> Result<Vec<wgpu::Buffer>, Error> {
        if transfers.is_empty() {
            return Ok(vec![]);
        }
        let limit = self.0.limits().max_buffer_size;
        if transfers
            .iter()
            .any(|t| t.descriptor.0.region.length() > limit)
        {
            return Err(Error::TooLarge);
        }
        let hal = unsafe { self.0.as_hal::<Api>() }.ok_or(Error::Unsupported)?;
        if !hal
            .enabled_device_extensions()
            .contains(&raw_gpu_handle_ash::EXTENSION)
        {
            return Err(Error::Unsupported);
        }
        let device = unsafe {
            raw_gpu_handle_ash::Device::new(
                hal.shared_instance().raw_instance(),
                hal.raw_physical_device(),
                hal.raw_device(),
            )
        };
        let mut owners = Vec::with_capacity(transfers.len());
        let mut acquires = Vec::with_capacity(transfers.len());
        for transfer in transfers {
            let size = transfer.descriptor.0.region.length();
            let allocation_size = transfer.descriptor.0.memory.allocation_size;
            let owner = unsafe { device.import(transfer)? };
            acquires.push(
                vk::BufferMemoryBarrier::default()
                    .buffer(owner.buffer())
                    .size(vk::WHOLE_SIZE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .dst_queue_family_index(hal.queue_family_index()),
            );
            owners.push((owner, size, allocation_size));
        }
        unsafe {
            submit_native(&hal, |cmd| {
                hal.raw_device().cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    Default::default(),
                    &[],
                    &acquires,
                    &[],
                )
            })
            .map_err(raw_gpu_handle_ash::Error::from)?;
        }
        Ok(owners
            .into_iter()
            .map(|(owner, size, allocation_size)| {
                let desc = wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage: wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                };
                let (buffer, memory) = owner.into_raw();
                // The managed HAL buffer assumes destruction of both Vulkan objects.
                unsafe {
                    let managed = wgpu::hal::vulkan::Buffer::from_raw_managed(
                        buffer,
                        memory,
                        0,
                        allocation_size,
                    );
                    self.0.create_buffer_from_hal::<Api>(managed, &desc)
                }
            })
            .collect())
    }
}

impl Import<Storage, Opaque> for Device<'_> {
    type Resource = wgpu::Buffer;
    type Error = Error;
    /// # Safety
    /// Follow the exclusive access and release requirements of [Device::import_buffers].
    unsafe fn import(&self, transfer: StorageTransfer) -> Result<wgpu::Buffer, Error> {
        unsafe { self.import_buffers(vec![transfer]) }.map(|mut v| v.remove(0))
    }
}
