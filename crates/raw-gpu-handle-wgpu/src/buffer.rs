//! Exportable and imported `wgpu::Buffer` interop (Vulkan & Direct3D 12).

use crate::{Error, conv};
use raw_gpu_handle::{
    BufferDescriptor, DeviceId, HandleError, HasDeviceId, HasRawMemoryHandle, MemoryHandleKind,
    RawMemoryHandle,
};
use raw_gpu_handle_ash::OwnedOsHandle;

/// Keeps the exported OS handle alive alongside a `wgpu::Buffer`.
#[derive(Debug)]
#[allow(dead_code)]
enum ExportHandleGuard {
    Vulkan(OwnedOsHandle),
    #[cfg(windows)]
    D3d12(raw_gpu_handle_d3d12::ExportedD3d12Buffer),
}

/// A [`wgpu::Buffer`] backed by exportable external GPU memory, together with
/// its [`BufferDescriptor`] and owning OS handle guard.
///
/// Keep this value (or its handle guard) alive while importers open the
/// descriptor's handle.
#[derive(Debug)]
pub struct ExportedBuffer {
    buffer: wgpu::Buffer,
    _guard: ExportHandleGuard,
    descriptor: BufferDescriptor,
}

impl ExportedBuffer {
    /// Returns a reference to the [`wgpu::Buffer`].
    #[inline]
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Returns the [`BufferDescriptor`] to pass to another API or device.
    #[inline]
    pub fn descriptor(&self) -> BufferDescriptor {
        self.descriptor
    }
}

impl HasDeviceId for ExportedBuffer {
    #[inline]
    fn device_id(&self) -> DeviceId {
        self.descriptor.memory.device_id
    }
}

impl HasRawMemoryHandle for ExportedBuffer {
    #[inline]
    fn raw_memory_handle(&self) -> Result<RawMemoryHandle, HandleError> {
        Ok(self.descriptor.memory.handle)
    }
}

/// Creates a [`wgpu::Buffer`] backed by exportable external memory and returns
/// an [`ExportedBuffer`] containing both the `wgpu::Buffer` and its
/// [`BufferDescriptor`].
pub fn create_exportable_buffer(
    device: &wgpu::Device,
    desc: &wgpu::BufferDescriptor<'_>,
    handle_kind: MemoryHandleKind,
) -> Result<ExportedBuffer, Error> {
    if desc.size == 0 {
        return Err(Error::InvalidDescriptor("buffer size must be non-zero"));
    }
    if desc.mapped_at_creation {
        return Err(Error::InvalidDescriptor(
            "exportable external wgpu buffers cannot set mapped_at_creation = true",
        ));
    }

    let raw_usage = conv::wgpu_buffer_usages_to_raw(desc.usage)?;

    unsafe {
        if let Some(hal_dev) = device.as_hal::<wgpu::hal::vulkan::Api>() {
            return create_exportable_vulkan_buffer_direct(
                device,
                &hal_dev,
                desc,
                raw_usage,
                handle_kind,
            );
        }

        #[cfg(windows)]
        if let Some(hal_dev) = device.as_hal::<wgpu::hal::dx12::Api>() {
            if handle_kind != MemoryHandleKind::D3D12ResourceNt {
                return Err(Error::UnsupportedMemoryHandleKind(handle_kind));
            }
            let exported = raw_gpu_handle_d3d12::ExportedD3d12Buffer::new(
                hal_dev.raw_device(),
                desc.size,
                raw_usage,
            )?;
            let buf_desc = exported.descriptor();
            let hal_buf = wgpu::hal::dx12::Device::buffer_from_raw(
                exported.resource().clone(),
                desc.size,
                None,
            );
            let wgpu_buf = device.create_buffer_from_hal::<wgpu::hal::dx12::Api>(hal_buf, desc);
            return Ok(ExportedBuffer {
                buffer: wgpu_buf,
                _guard: ExportHandleGuard::D3d12(exported),
                descriptor: buf_desc,
            });
        }
    }

    Err(Error::UnsupportedBackend)
}

unsafe fn create_exportable_vulkan_buffer_direct(
    device: &wgpu::Device,
    hal_dev: &wgpu::hal::vulkan::Device,
    desc: &wgpu::BufferDescriptor<'_>,
    raw_usage: raw_gpu_handle::BufferUsage,
    handle_kind: MemoryHandleKind,
) -> Result<ExportedBuffer, Error> {
    use ash::vk;

    let instance = hal_dev.shared_instance().raw_instance();
    let phys = hal_dev.raw_physical_device();
    let vk_dev = hal_dev.raw_device();

    let vk_handle_type = raw_gpu_handle_ash::conv::memory_handle_kind_to_vk(handle_kind)?;
    let vk_usage = raw_gpu_handle_ash::conv::buffer_usage_to_vk(raw_usage);
    let mut ext_buf_info =
        vk::ExternalMemoryBufferCreateInfo::default().handle_types(vk_handle_type);
    let buf_info = vk::BufferCreateInfo::default()
        .size(desc.size)
        .usage(vk_usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut ext_buf_info);

    let vk_buf = unsafe { vk_dev.create_buffer(&buf_info, None) }
        .map_err(raw_gpu_handle_ash::Error::from)?;
    let reqs = unsafe { vk_dev.get_buffer_memory_requirements(vk_buf) };

    let memory_type_index = match unsafe {
        raw_gpu_handle_ash::find_memory_type_index(
            instance,
            phys,
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .or_else(|_| {
            raw_gpu_handle_ash::find_memory_type_index(
                instance,
                phys,
                reqs.memory_type_bits,
                vk::MemoryPropertyFlags::empty(),
            )
        })
    } {
        Ok(i) => i,
        Err(e) => {
            unsafe { vk_dev.destroy_buffer(vk_buf, None) };
            return Err(e.into());
        }
    };

    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(vk_buf);
    let mut export_alloc = vk::ExportMemoryAllocateInfo::default().handle_types(vk_handle_type);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size)
        .memory_type_index(memory_type_index)
        .push_next(&mut dedicated)
        .push_next(&mut export_alloc);

    let vk_mem = match unsafe { vk_dev.allocate_memory(&alloc_info, None) } {
        Ok(m) => m,
        Err(e) => {
            unsafe { vk_dev.destroy_buffer(vk_buf, None) };
            return Err(raw_gpu_handle_ash::Error::from(e).into());
        }
    };

    if let Err(e) = unsafe { vk_dev.bind_buffer_memory(vk_buf, vk_mem, 0) } {
        unsafe {
            vk_dev.free_memory(vk_mem, None);
            vk_dev.destroy_buffer(vk_buf, None);
        }
        return Err(raw_gpu_handle_ash::Error::from(e).into());
    }

    let (os_handle, raw_handle) = match unsafe {
        raw_gpu_handle_ash::memory::export_memory_handle(instance, vk_dev, vk_mem, handle_kind)
    } {
        Ok(pair) => pair,
        Err(e) => {
            unsafe {
                vk_dev.free_memory(vk_mem, None);
                vk_dev.destroy_buffer(vk_buf, None);
            }
            return Err(e.into());
        }
    };

    let dev_id = unsafe { raw_gpu_handle_ash::device_id(instance, phys) };
    let buf_desc = BufferDescriptor {
        memory: raw_gpu_handle::MemoryDescriptor {
            handle: raw_handle,
            device_id: dev_id,
            allocation_size: reqs.size,
            offset: 0,
            size: desc.size,
            alignment: reqs.alignment,
            dedicated: true,
        },
        usage: raw_usage,
    };

    let hal_buf = unsafe { wgpu::hal::vulkan::Buffer::from_raw_managed(vk_buf, vk_mem, 0, reqs.size) };
    let wgpu_buf = unsafe { device.create_buffer_from_hal::<wgpu::hal::vulkan::Api>(hal_buf, desc) };

    Ok(ExportedBuffer {
        buffer: wgpu_buf,
        _guard: ExportHandleGuard::Vulkan(os_handle),
        descriptor: buf_desc,
    })
}

/// Imports a shared buffer described by `desc` into a [`wgpu::Device`].
///
/// On Unix, the underlying POSIX file descriptor is duplicated before being
/// handed to Vulkan, so the caller's `desc` remains valid and reusable.
///
/// # Safety
/// - `desc` must reference a live external GPU buffer allocation compatible
///   with `device`.
/// - The caller is responsible for GPU synchronization between the producer and
///   consumer.
pub unsafe fn import_buffer(
    device: &wgpu::Device,
    desc: &BufferDescriptor,
    usage: wgpu::BufferUsages,
    label: Option<&str>,
) -> Result<wgpu::Buffer, Error> {
    if desc.memory.size == 0 {
        return Err(Error::InvalidDescriptor("buffer size must be non-zero"));
    }
    let raw_usage = conv::wgpu_buffer_usages_to_raw(usage)?;
    let wgpu_desc = wgpu::BufferDescriptor {
        label,
        size: desc.memory.size,
        usage,
        mapped_at_creation: false,
    };

    unsafe {
        if let Some(hal_dev) = device.as_hal::<wgpu::hal::vulkan::Api>() {
            let instance = hal_dev.shared_instance().raw_instance();
            let phys = hal_dev.raw_physical_device();
            let vk_dev = hal_dev.raw_device();

            let imported = raw_gpu_handle_ash::ImportedBuffer::import(
                instance,
                phys,
                vk_dev,
                desc,
                Some(raw_usage),
            )?;
            let (vk_buf, vk_mem) = imported.into_raw();
            let hal_buf = wgpu::hal::vulkan::Buffer::from_raw_managed(
                vk_buf,
                vk_mem,
                desc.memory.offset,
                desc.memory.allocation_size,
            );
            return Ok(
                device.create_buffer_from_hal::<wgpu::hal::vulkan::Api>(hal_buf, &wgpu_desc),
            );
        }

        #[cfg(windows)]
        if let Some(hal_dev) = device.as_hal::<wgpu::hal::dx12::Api>() {
            let resource = raw_gpu_handle_d3d12::import_buffer(hal_dev.raw_device(), desc)?;
            let hal_buf =
                wgpu::hal::dx12::Device::buffer_from_raw(resource, desc.memory.size, None);
            return Ok(device.create_buffer_from_hal::<wgpu::hal::dx12::Api>(hal_buf, &wgpu_desc));
        }
    }

    Err(Error::UnsupportedBackend)
}
