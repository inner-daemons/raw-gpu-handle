//! Exportable and imported Vulkan (`ash`) buffers backed by external memory.

use crate::os_handle::OwnedOsHandle;
use crate::{Error, conv, device, memory};
use ash::vk;
use raw_gpu_handle::{
    BufferDescriptor, BufferUsage, DeviceId, HandleError, HasDeviceId, HasRawMemoryHandle,
    MemoryDescriptor, MemoryHandleKind, RawMemoryHandle,
};

/// A Vulkan buffer allocated with exportable dedicated external memory.
///
/// Destroying/dropping this value destroys the `vk::Buffer`, frees the
/// `vk::DeviceMemory`, and closes the exported OS handle.
pub struct ExportedBuffer {
    device: ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    _os_handle: OwnedOsHandle,
    descriptor: BufferDescriptor,
}

impl std::fmt::Debug for ExportedBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExportedBuffer")
            .field("buffer", &self.buffer)
            .field("memory", &self.memory)
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl ExportedBuffer {
    /// Creates a new `vk::Buffer` backed by exportable dedicated memory and
    /// exports its OS handle.
    ///
    /// # Safety
    /// - `instance`, `physical_device`, and `device` must be valid Vulkan handles.
    /// - The required external memory extension for `handle_kind` must be enabled
    ///   on `device`.
    pub unsafe fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        size: u64,
        usage: BufferUsage,
        handle_kind: MemoryHandleKind,
    ) -> Result<Self, Error> {
        if size == 0 {
            return Err(Error::InvalidDescriptor("buffer size must be non-zero"));
        }

        let vk_handle_type = conv::memory_handle_kind_to_vk(handle_kind)?;
        let vk_usage = conv::buffer_usage_to_vk(usage);
        let mut ext_buf_info =
            vk::ExternalMemoryBufferCreateInfo::default().handle_types(vk_handle_type);
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk_usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_buf_info);

        let buffer = unsafe { device.create_buffer(&buf_info, None) }?;
        let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };

        let memory_type_index = match unsafe {
            device::find_memory_type_index(
                instance,
                physical_device,
                reqs.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .or_else(|_| {
                device::find_memory_type_index(
                    instance,
                    physical_device,
                    reqs.memory_type_bits,
                    vk::MemoryPropertyFlags::empty(),
                )
            })
        } {
            Ok(idx) => idx,
            Err(e) => {
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };

        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let mut export_info = vk::ExportMemoryAllocateInfo::default().handle_types(vk_handle_type);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(memory_type_index)
            .push_next(&mut dedicated_info)
            .push_next(&mut export_info);

        let vk_mem = match unsafe { device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(e.into());
            }
        };

        if let Err(e) = unsafe { device.bind_buffer_memory(buffer, vk_mem, 0) } {
            unsafe {
                device.free_memory(vk_mem, None);
                device.destroy_buffer(buffer, None);
            }
            return Err(e.into());
        }

        let (os_handle, raw_handle) =
            match unsafe { memory::export_memory_handle(instance, device, vk_mem, handle_kind) } {
                Ok(pair) => pair,
                Err(e) => {
                    unsafe {
                        device.free_memory(vk_mem, None);
                        device.destroy_buffer(buffer, None);
                    }
                    return Err(e);
                }
            };

        let dev_id = unsafe { device::device_id(instance, physical_device) };
        let descriptor = BufferDescriptor {
            memory: MemoryDescriptor {
                handle: raw_handle,
                device_id: dev_id,
                allocation_size: reqs.size,
                offset: 0,
                size,
                alignment: reqs.alignment,
                dedicated: true,
            },
            usage,
        };

        Ok(Self {
            device: device.clone(),
            buffer,
            memory: vk_mem,
            _os_handle: os_handle,
            descriptor,
        })
    }

    /// Returns the underlying `vk::Buffer`.
    #[inline]
    pub fn buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// Returns the underlying `vk::DeviceMemory`.
    #[inline]
    pub fn memory(&self) -> vk::DeviceMemory {
        self.memory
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

impl Drop for ExportedBuffer {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

/// A Vulkan buffer imported from a [`BufferDescriptor`].
///
/// Destroys its `vk::Buffer` and frees its imported `vk::DeviceMemory` on drop
/// unless unwrapped with [`into_raw`](Self::into_raw).
pub struct ImportedBuffer {
    device: ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    descriptor: BufferDescriptor,
    owned: bool,
}

impl std::fmt::Debug for ImportedBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImportedBuffer")
            .field("buffer", &self.buffer)
            .field("memory", &self.memory)
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl ImportedBuffer {
    /// Imports a shared buffer from `desc` into `device`.
    ///
    /// If `usage_override` is `Some`, it overrides `desc.usage` when creating
    /// the local `vk::Buffer`.
    ///
    /// # Safety
    /// - `instance`, `physical_device`, and `device` must be valid Vulkan handles.
    /// - `desc` must reference a live, compatible external buffer allocation.
    pub unsafe fn import(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        desc: &BufferDescriptor,
        usage_override: Option<BufferUsage>,
    ) -> Result<Self, Error> {
        if desc.memory.size == 0 {
            return Err(Error::InvalidDescriptor("buffer size must be non-zero"));
        }

        let usage = usage_override.unwrap_or(desc.usage);
        let vk_handle_type = conv::memory_handle_kind_to_vk(desc.memory.handle.kind())?;
        let mut ext_buf_info =
            vk::ExternalMemoryBufferCreateInfo::default().handle_types(vk_handle_type);
        let buf_info = vk::BufferCreateInfo::default()
            .size(desc.memory.size)
            .usage(conv::buffer_usage_to_vk(usage))
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_buf_info);

        let buffer = unsafe { device.create_buffer(&buf_info, None) }?;
        let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };

        let vk_mem = match unsafe {
            memory::import_memory(
                instance,
                physical_device,
                device,
                &desc.memory,
                &reqs,
                Some(buffer),
                None,
            )
        } {
            Ok(m) => m,
            Err(e) => {
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };

        if let Err(e) = unsafe { device.bind_buffer_memory(buffer, vk_mem, desc.memory.offset) } {
            unsafe {
                device.free_memory(vk_mem, None);
                device.destroy_buffer(buffer, None);
            }
            return Err(e.into());
        }

        Ok(Self {
            device: device.clone(),
            buffer,
            memory: vk_mem,
            descriptor: *desc,
            owned: true,
        })
    }

    /// Returns the imported `vk::Buffer`.
    #[inline]
    pub fn buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// Returns the imported `vk::DeviceMemory`.
    #[inline]
    pub fn memory(&self) -> vk::DeviceMemory {
        self.memory
    }

    /// Returns the descriptor this buffer was imported from.
    #[inline]
    pub fn descriptor(&self) -> BufferDescriptor {
        self.descriptor
    }

    /// Consumes this wrapper and returns `(vk::Buffer, vk::DeviceMemory)`
    /// without destroying them (caller assumes ownership).
    #[inline]
    pub fn into_raw(mut self) -> (vk::Buffer, vk::DeviceMemory) {
        self.owned = false;
        (self.buffer, self.memory)
    }
}

impl Drop for ImportedBuffer {
    fn drop(&mut self) {
        if self.owned {
            unsafe {
                self.device.destroy_buffer(self.buffer, None);
                self.device.free_memory(self.memory, None);
            }
        }
    }
}
