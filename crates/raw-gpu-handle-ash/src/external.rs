#[cfg(target_os = "linux")]
use ash::khr::external_memory_fd;
use ash::vk;
use raw_gpu_handle::vulkan::Opaque;
#[cfg(windows)]
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
#[cfg(target_os = "linux")]
pub const EXTENSION: &std::ffi::CStr = external_memory_fd::NAME;
#[cfg(windows)]
pub const EXTENSION: &std::ffi::CStr = ash::khr::external_memory_win32::NAME;
#[cfg(windows)]
const KIND: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32;
use raw_gpu_handle::{Buffer, DeviceId, Export, External, Import, Region};
#[cfg(target_os = "linux")]
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};

#[cfg(target_os = "linux")]
const KIND: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::TRANSFER_SRC;

pub use raw_gpu_handle::vulkan::{Dedicated, Storage, StorageTransfer, Transfer};

/// Pick an allowed memory type with all the `required` flags, favoring one
/// that also has the `preferred` flags.
fn memory_type_index(
    types: &[vk::MemoryType],
    allowed: u32,
    required: vk::MemoryPropertyFlags,
    preferred: vk::MemoryPropertyFlags,
) -> Option<u32> {
    let find = |flags| {
        types
            .iter()
            .enumerate()
            .position(|(i, t)| allowed & (1 << i) != 0 && t.property_flags.contains(flags))
    };
    find(required | preferred)
        .or_else(|| find(required))
        .map(|i| i as u32)
}

fn storage_usage() -> vk::BufferUsageFlags {
    USAGE | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid or unsupported 2D image dimensions")]
    ImageExtent,
    #[error("Vulkan failed: {0}")]
    Vulkan(#[from] vk::Result),
    #[error("driver does not support the requested opaque handle operation")]
    Unsupported,
    #[error("no compatible host-visible coherent memory type")]
    MemoryType,
    #[error("incompatible device, driver or allocation metadata")]
    Incompatible,
    #[error("expected a nonempty whole number of 4-byte words")]
    Size,
}

/// A borrowed, extension-enabled Vulkan device.
#[derive(Clone, Copy)]
pub struct Device<'a> {
    instance: &'a ash::Instance,
    physical: vk::PhysicalDevice,
    raw: &'a ash::Device,
}

/// Identify a Vulkan physical device before opening a logical device.
///
/// # Safety
/// Use a live Vulkan 1.1+ instance and a physical device enumerated by it.
pub unsafe fn physical_device_id(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> DeviceId {
    let mut id = vk::PhysicalDeviceIDProperties::default();
    unsafe {
        instance.get_physical_device_properties2(
            physical,
            &mut vk::PhysicalDeviceProperties2::default().push_next(&mut id),
        )
    };
    DeviceId {
        device_uuid: id.device_uuid,
        driver_uuid: id.driver_uuid,
    }
}

impl<'a> Device<'a> {
    /// # Safety
    /// All objects must belong together, support Vulkan 1.1 or later and
    /// remain live for 'a. Enable the platform external memory extension on the device.
    pub unsafe fn new(
        instance: &'a ash::Instance,
        physical: vk::PhysicalDevice,
        raw: &'a ash::Device,
    ) -> Self {
        Self {
            instance,
            physical,
            raw,
        }
    }

    /// UUID pair used in exported descriptors.
    pub fn id(&self) -> DeviceId {
        unsafe { physical_device_id(self.instance, self.physical) }
    }

    fn memory_type_index(
        &self,
        allowed: u32,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical)
        };
        memory_type_index(props.memory_types_as_slice(), allowed, required, preferred)
    }

    fn create(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        feature: vk::ExternalMemoryFeatureFlags,
    ) -> Result<(Allocation<'a>, vk::MemoryRequirements), Error> {
        if size == 0 || !size.is_multiple_of(4) {
            return Err(Error::Size);
        }
        let mut props = vk::ExternalBufferProperties::default();
        let query = vk::PhysicalDeviceExternalBufferInfo::default()
            .usage(usage)
            .handle_type(KIND);
        unsafe {
            self.instance
                .get_physical_device_external_buffer_properties(self.physical, &query, &mut props)
        };
        if !props
            .external_memory_properties
            .external_memory_features
            .contains(feature)
        {
            return Err(Error::Unsupported);
        }
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(KIND);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external);
        let buffer = unsafe { self.raw.create_buffer(&info, None)? };
        let req = unsafe { self.raw.get_buffer_memory_requirements(buffer) };
        Ok((
            Allocation {
                device: *self,
                buffer,
                memory: vk::DeviceMemory::null(),
            },
            req,
        ))
    }

    /// Initialize a fresh allocation via coherent host memory. No queue work
    /// is submitted, so the first GPU use can be on the importing device.
    pub fn upload(&self, bytes: &[u8]) -> Result<Upload<'a>, Error> {
        let size = bytes.len() as u64;
        let flags = vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
        let (owner, descriptor) =
            self.exportable(size, USAGE, flags, vk::MemoryPropertyFlags::empty())?;
        unsafe {
            let ptr = self
                .raw
                .map_memory(owner.memory, 0, size, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast(), bytes.len());
            self.raw.unmap_memory(owner.memory);
        }
        Ok(Upload { owner, descriptor })
    }

    /// Create an uninitialized storage buffer. Fill the entire buffer, release
    /// ownership to EXTERNAL and finish the submission before export.
    pub fn create_storage(&self, size: u64) -> Result<StorageBuffer<'a>, Error> {
        let (owner, descriptor) = self.exportable(
            size,
            storage_usage(),
            vk::MemoryPropertyFlags::empty(),
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        Ok(StorageBuffer {
            owner,
            descriptor: Storage(descriptor),
        })
    }

    fn exportable(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Result<(Allocation<'a>, Buffer<Dedicated>), Error> {
        let (mut owner, req) =
            self.create(size, usage, vk::ExternalMemoryFeatureFlags::EXPORTABLE)?;
        let index = self
            .memory_type_index(req.memory_type_bits, required, preferred)
            .ok_or(Error::MemoryType)?;
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(owner.buffer);
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(KIND);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(index)
            .push_next(&mut dedicated)
            .push_next(&mut export);
        unsafe {
            owner.memory = self.raw.allocate_memory(&info, None)?;
            self.raw.bind_buffer_memory(owner.buffer, owner.memory, 0)?;
        }
        let memory = Dedicated {
            id: self.id(),
            allocation_size: req.size,
            memory_type: index,
        };
        let region = Region::new(0, size, req.size, req.alignment).ok_or(Error::Incompatible)?;
        Ok((owner, Buffer { memory, region }))
    }
}

pub struct StorageBuffer<'a> {
    owner: Allocation<'a>,
    descriptor: Storage,
}
impl StorageBuffer<'_> {
    pub fn buffer(&self) -> vk::Buffer {
        self.owner.buffer
    }
}
impl Export<Storage, Opaque> for StorageBuffer<'_> {
    type Error = Error;
    fn export(self) -> Result<StorageTransfer, Error> {
        Ok(External {
            descriptor: self.descriptor,
            handle: self.owner.device.export_memory(self.owner.memory)?,
        })
    }
}

/// A fully initialized producer allocation with no outstanding device work.
pub struct Upload<'a> {
    owner: Allocation<'a>,
    descriptor: Buffer<Dedicated>,
}

impl Export<Buffer<Dedicated>, Opaque> for Upload<'_> {
    type Error = Error;
    fn export(self) -> Result<Transfer, Error> {
        let handle = self.owner.device.export_memory(self.owner.memory)?;
        // The exported handle retains the payload after the source objects drop.
        Ok(External {
            descriptor: self.descriptor,
            handle,
        })
    }
}

/// Owns the Vulkan objects until explicitly transferred to another owner.
pub struct Allocation<'a> {
    device: Device<'a>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}
impl Allocation<'_> {
    pub fn buffer(&self) -> vk::Buffer {
        self.buffer
    }
    /// Caller takes responsibility for destroying the buffer then freeing
    /// memory on this device after all pending work completes.
    pub fn into_raw(self) -> (vk::Buffer, vk::DeviceMemory) {
        let parts = (self.buffer, self.memory);
        std::mem::forget(self);
        parts
    }
}
impl Drop for Allocation<'_> {
    fn drop(&mut self) {
        unsafe {
            self.device.raw.destroy_buffer(self.buffer, None);
            if self.memory != vk::DeviceMemory::null() {
                self.device.raw.free_memory(self.memory, None)
            }
        }
    }
}

fn compatible(d: &Buffer<Dedicated>, id: DeviceId, req: vk::MemoryRequirements) -> bool {
    d.memory.id == id
        && d.region.offset() == 0
        && d.region.length() <= req.size
        && d.memory.allocation_size == req.size
        && d.memory.memory_type < 32
        && req.memory_type_bits & (1 << d.memory.memory_type) != 0
}

impl<'a> Import<Buffer<Dedicated>, Opaque> for Device<'a> {
    type Resource = Allocation<'a>;
    type Error = Error;
    unsafe fn import(&self, transfer: Transfer) -> Result<Allocation<'a>, Error> {
        self.import_buffer(transfer, USAGE)
    }
}

impl<'a> Import<Storage, Opaque> for Device<'a> {
    type Resource = Allocation<'a>;
    type Error = Error;
    unsafe fn import(&self, t: StorageTransfer) -> Result<Allocation<'a>, Error> {
        self.import_buffer(
            External {
                descriptor: t.descriptor.0,
                handle: t.handle,
            },
            storage_usage(),
        )
    }
}
impl<'a> Device<'a> {
    fn import_buffer(
        &self,
        transfer: Transfer,
        usage: vk::BufferUsageFlags,
    ) -> Result<Allocation<'a>, Error> {
        let d = transfer.descriptor;
        let (mut owner, req) = self.create(
            d.region.length(),
            usage,
            vk::ExternalMemoryFeatureFlags::IMPORTABLE,
        )?;
        if !compatible(&d, self.id(), req) {
            return Err(Error::Incompatible);
        }
        owner.memory = self.import_memory(
            transfer.handle,
            d.memory,
            vk::MemoryDedicatedAllocateInfo::default().buffer(owner.buffer),
        )?;
        unsafe {
            self.raw.bind_buffer_memory(owner.buffer, owner.memory, 0)?;
        }
        Ok(owner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selects_preferred_then_required_memory_types() {
        use vk::MemoryPropertyFlags as Flags;
        let types = [
            Flags::HOST_VISIBLE,
            Flags::DEVICE_LOCAL,
            Flags::DEVICE_LOCAL,
        ]
        .map(|f| vk::MemoryType {
            property_flags: f,
            heap_index: 0,
        });
        let pick =
            |allowed, required| memory_type_index(&types, allowed, required, Flags::DEVICE_LOCAL);
        assert_eq!(pick(0b111, Flags::empty()), Some(1));
        assert_eq!(pick(0b101, Flags::empty()), Some(2));
        assert_eq!(pick(0b001, Flags::empty()), Some(0));
        assert_eq!(pick(0b111, Flags::HOST_VISIBLE), Some(0));
        assert_eq!(pick(0b110, Flags::HOST_VISIBLE), None);
        assert_eq!(pick(0, Flags::empty()), None);
    }

    #[test]
    fn checks_device_size_and_memory_mask() {
        let id = DeviceId {
            device_uuid: [1; 16],
            driver_uuid: [2; 16],
        };
        let mut d = Buffer {
            memory: Dedicated {
                id,
                allocation_size: 64,
                memory_type: 1,
            },
            region: Region::new(0, 8, 64, 4).unwrap(),
        };
        let req = vk::MemoryRequirements {
            size: 64,
            alignment: 4,
            memory_type_bits: 2,
        };
        assert!(compatible(&d, id, req));
        for index in [0, 32, u32::MAX] {
            d.memory.memory_type = index;
            assert!(!compatible(&d, id, req))
        }
        d.memory.memory_type = 1;
        d.memory.id.driver_uuid = [3; 16];
        assert!(!compatible(&d, id, req));
        d.memory.id = id;
        d.memory.allocation_size = 8;
        assert!(!compatible(&d, id, req));
    }
}

mod sync;
pub use sync::{SEMAPHORE_EXTENSION, SEMAPHORE_KIND};

impl Device<'_> {
    fn export_memory(&self, memory: vk::DeviceMemory) -> Result<Opaque, Error> {
        let dev = self;
        #[cfg(windows)]
        let handle = unsafe {
            let ext = ash::khr::external_memory_win32::Device::new(dev.instance, dev.raw);
            let info = vk::MemoryGetWin32HandleInfoKHR::default()
                .memory(memory)
                .handle_type(KIND);
            OwnedHandle::from_raw_handle(ext.get_memory_win32_handle(&info)? as _)
        };
        #[cfg(target_os = "linux")]
        let handle = {
            let ext = external_memory_fd::Device::new(dev.instance, dev.raw);
            let info = vk::MemoryGetFdInfoKHR::default()
                .memory(memory)
                .handle_type(KIND);
            unsafe { OwnedFd::from_raw_fd(ext.get_memory_fd(&info)?) }
        };

        Ok(Opaque(handle))
    }
    fn import_memory(
        &self,
        opaque: Opaque,
        d: Dedicated,
        mut dedicated: vk::MemoryDedicatedAllocateInfo<'_>,
    ) -> Result<vk::DeviceMemory, Error> {
        let handle = opaque.0;

        #[cfg(windows)]
        let mut import = vk::ImportMemoryWin32HandleInfoKHR::default()
            .handle_type(KIND)
            .handle(handle.as_raw_handle() as _);
        #[cfg(target_os = "linux")]
        let mut import = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(KIND)
            .fd(handle.as_raw_fd());
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(d.allocation_size)
            .memory_type_index(d.memory_type)
            .push_next(&mut dedicated)
            .push_next(&mut import);
        unsafe {
            let memory = self.raw.allocate_memory(&info, None)?;
            // Vulkan consumes the descriptor only on successful allocation.
            // NT handles remain application-owned and close on drop.
            #[cfg(target_os = "linux")]
            let _ = handle.into_raw_fd();

            Ok(memory)
        }
    }
}

mod image;
pub use image::Image;
