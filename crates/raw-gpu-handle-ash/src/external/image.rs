use super::*;
use raw_gpu_handle::vulkan::{ImageTransfer, Rgba8Image};

/// Dedicated RGBA8 image. Finish all GPU use before dropping or exporting.
/// Imported images must be acquired from QUEUE_FAMILY_EXTERNAL in GENERAL.
pub struct Image<'a> {
    device: Device<'a>,
    raw: vk::Image,
    memory: vk::DeviceMemory,
    desc: Rgba8Image,
    exportable: bool,
}

impl Image<'_> {
    pub fn descriptor(&self) -> Rgba8Image {
        self.desc
    }
    pub fn device_handle(&self) -> vk::Device {
        self.device.raw.handle()
    }
    pub fn is_imported(&self) -> bool {
        !self.exportable
    }

    /// Transfer destruction responsibility for the image and dedicated
    /// allocation. Destroy the image first, only after all uses complete.
    pub fn into_raw(self) -> (vk::Image, vk::DeviceMemory) {
        let pair = (self.raw, self.memory);
        std::mem::forget(self);
        pair
    }

    pub fn raw(&self) -> vk::Image {
        self.raw
    }
}

impl Drop for Image<'_> {
    fn drop(&mut self) {
        unsafe {
            self.device.raw.destroy_image(self.raw, None);
            if self.memory != vk::DeviceMemory::null() {
                self.device.raw.free_memory(self.memory, None)
            }
        }
    }
}

impl<'a> Device<'a> {
    /// Create an uninitialized image in UNDEFINED layout. Initialize every
    /// texel and release ownership before handing it to another API.
    pub fn create_image(&self, width: u32, height: u32) -> Result<Image<'a>, Error> {
        self.image(width, height, false, None)
    }

    /// Like create_image, with SAMPLED usage for direct shader access.
    pub fn create_sampled_image(&self, width: u32, height: u32) -> Result<Image<'a>, Error> {
        self.image(width, height, true, None)
    }

    fn image(
        &self,
        width: u32,
        height: u32,
        sampled: bool,
        transfer: Option<ImageTransfer>,
    ) -> Result<Image<'a>, Error> {
        let format = vk::Format::R8G8B8A8_UNORM;
        let mut usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        if sampled {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(KIND);
        let query = vk::PhysicalDeviceImageFormatInfo2::default()
            .ty(vk::ImageType::TYPE_2D)
            .format(format)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .push_next(&mut external);
        let mut caps = vk::ExternalImageFormatProperties::default();
        let mut props = vk::ImageFormatProperties2::default().push_next(&mut caps);
        unsafe {
            self.instance.get_physical_device_image_format_properties2(
                self.physical,
                &query,
                &mut props,
            )?
        };
        let max = props.image_format_properties.max_extent;
        if width == 0 || height == 0 || width > max.width || height > max.height {
            return Err(Error::ImageExtent);
        }
        let required = if transfer.is_some() {
            vk::ExternalMemoryFeatureFlags::IMPORTABLE
        } else {
            vk::ExternalMemoryFeatureFlags::EXPORTABLE
        };
        if !caps
            .external_memory_properties
            .external_memory_features
            .contains(required)
        {
            return Err(Error::Unsupported);
        }
        let mut ext = vk::ExternalMemoryImageCreateInfo::default().handle_types(KIND);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext);
        let id = self.id();
        let raw = unsafe { self.raw.create_image(&info, None)? };
        let req = unsafe { self.raw.get_image_memory_requirements(raw) };
        let memory = Dedicated {
            id,
            allocation_size: req.size,
            // Chosen below when exporting; imports use the producer's type.
            memory_type: 0,
        };
        let mut owner = Image {
            device: *self,
            raw,
            memory: vk::DeviceMemory::null(),
            desc: Rgba8Image {
                sampled,
                width,
                height,
                memory,
            },
            exportable: transfer.is_none(),
        };
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(raw);
        if let Some(t) = transfer {
            let d = t.descriptor.memory;
            if d.id != id
                || d.allocation_size != req.size
                || d.memory_type >= 32
                || req.memory_type_bits & (1 << d.memory_type) == 0
            {
                return Err(Error::Incompatible);
            }
            owner.desc = t.descriptor;
            owner.memory = self.import_memory(t.handle, d, dedicated)?;
        } else {
            if req.memory_type_bits == 0 {
                return Err(Error::Unsupported);
            }
            let index = self
                .memory_type_index(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::empty(),
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )
                .ok_or(Error::Unsupported)?;
            owner.desc.memory.memory_type = index;
            let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(KIND);
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(index)
                .push_next(&mut dedicated)
                .push_next(&mut export);
            owner.memory = unsafe { self.raw.allocate_memory(&alloc, None)? };
        }
        unsafe { self.raw.bind_image_memory(raw, owner.memory, 0)? };
        Ok(owner)
    }
}

impl Export<Rgba8Image, Opaque> for Image<'_> {
    type Error = Error;
    fn export(self) -> Result<ImageTransfer, Error> {
        if !self.exportable {
            return Err(Error::Unsupported);
        }
        Ok(External {
            descriptor: self.desc,
            handle: self.device.export_memory(self.memory)?,
        })
    }
}

impl<'a> Import<Rgba8Image, Opaque> for Device<'a> {
    type Resource = Image<'a>;
    type Error = Error;
    /// # Safety
    /// The image must match the profile exactly and be fully initialized,
    /// released to EXTERNAL in GENERAL, idle and exclusively transferred.
    unsafe fn import(&self, t: ImageTransfer) -> Result<Image<'a>, Error> {
        self.image(
            t.descriptor.width,
            t.descriptor.height,
            t.descriptor.sampled,
            Some(t),
        )
    }
}
