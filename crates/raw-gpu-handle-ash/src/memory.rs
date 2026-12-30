//! Low-level Vulkan external `vk::DeviceMemory` export and import helpers.

use crate::os_handle::OwnedOsHandle;
use crate::{Error, conv, device};
use ash::vk;
use raw_gpu_handle::{MemoryDescriptor, MemoryHandleKind, RawMemoryHandle};

/// Exports a platform OS handle from an exportable `vk::DeviceMemory`.
///
/// # Safety
/// - `instance`, `device`, and `memory` must be valid Vulkan handles.
/// - `memory` must have been allocated with `VkExportMemoryAllocateInfo`
///   including `kind`.
/// - The corresponding platform extension (`VK_KHR_external_memory_fd` or
///   `VK_KHR_external_memory_win32`) must be enabled on `device`.
pub unsafe fn export_memory_handle(
    instance: &ash::Instance,
    device: &ash::Device,
    memory: vk::DeviceMemory,
    kind: MemoryHandleKind,
) -> Result<(OwnedOsHandle, RawMemoryHandle), Error> {
    let vk_kind = conv::memory_handle_kind_to_vk(kind)?;

    match kind {
        #[cfg(unix)]
        MemoryHandleKind::OpaqueFd | MemoryHandleKind::DmaBufFd => {
            let ext = ash::khr::external_memory_fd::Device::new(instance, device);
            let info = vk::MemoryGetFdInfoKHR::default()
                .memory(memory)
                .handle_type(vk_kind);
            let raw_fd = unsafe { ext.get_memory_fd(&info) }?;
            let owned = unsafe { OwnedOsHandle::from_raw_fd(raw_fd) }?;
            let raw_handle = owned.as_memory_handle(kind)?;
            Ok((owned, raw_handle))
        }
        #[cfg(windows)]
        MemoryHandleKind::Win32OpaqueNt
        | MemoryHandleKind::Win32OpaqueKmt
        | MemoryHandleKind::D3D12ResourceNt
        | MemoryHandleKind::D3D12HeapNt
        | MemoryHandleKind::D3D11TextureNt => {
            let ext = ash::khr::external_memory_win32::Device::new(instance, device);
            let info = vk::MemoryGetWin32HandleInfoKHR::default()
                .memory(memory)
                .handle_type(vk_kind);
            let raw_h = unsafe { ext.get_memory_win32_handle(&info) }?;
            let owned = OwnedOsHandle::from_raw_win32(raw_h)?;
            let raw_handle = owned.as_memory_handle(kind)?;
            Ok((owned, raw_handle))
        }
        _ => {
            let _ = (instance, device, memory, vk_kind);
            Err(Error::UnsupportedMemoryHandleKind(kind))
        }
    }
}

/// Imports external memory described by `desc` into `device` as a
/// `vk::DeviceMemory`.
///
/// On Unix, this duplicates the caller's file descriptor with `F_DUPFD_CLOEXEC`
/// before handing it to Vulkan, so the caller's `RawFdHandle` remains valid and
/// may be imported into multiple devices or closed independently.
///
/// # Safety
/// - `instance`, `physical_device`, and `device` must be valid Vulkan handles.
/// - `desc.handle` must be a valid external memory handle compatible with
///   `mem_reqs` and `dedicated_buffer`/`dedicated_image`.
/// - The corresponding external memory extension must be enabled on `device`.
pub unsafe fn import_memory(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    desc: &MemoryDescriptor,
    mem_reqs: &vk::MemoryRequirements,
    dedicated_buffer: Option<vk::Buffer>,
    dedicated_image: Option<vk::Image>,
) -> Result<vk::DeviceMemory, Error> {
    let target_id = unsafe { device::device_id(instance, physical_device) };
    let compatible = if desc.handle.is_driver_opaque() {
        target_id.is_same_driver(&desc.device_id)
    } else {
        target_id.is_same_device(&desc.device_id)
    };
    if !compatible {
        return Err(Error::IncompatibleDevice);
    }

    let allocation_size = desc.allocation_size.max(mem_reqs.size);
    let vk_kind = conv::memory_handle_kind_to_vk(desc.handle.kind())?;

    let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default();
    if let Some(buf) = dedicated_buffer {
        dedicated_info = dedicated_info.buffer(buf);
    }
    if let Some(img) = dedicated_image {
        dedicated_info = dedicated_info.image(img);
    }
    let use_dedicated = desc.dedicated && (dedicated_buffer.is_some() || dedicated_image.is_some());

    match desc.handle {
        #[cfg(unix)]
        RawMemoryHandle::OpaqueFd(fd) | RawMemoryHandle::DmaBufFd(fd) => {
            use std::os::fd::IntoRawFd;

            let owned_dup = crate::os_handle::dup_fd(fd)?;
            let dup_raw = {
                use std::os::fd::AsRawFd;
                owned_dup.as_raw_fd()
            };

            let mut type_bits = mem_reqs.memory_type_bits;
            if matches!(desc.handle, RawMemoryHandle::DmaBufFd(_)) {
                let ext = ash::khr::external_memory_fd::Device::new(instance, device);
                let mut fd_props = vk::MemoryFdPropertiesKHR::default();
                unsafe { ext.get_memory_fd_properties(vk_kind, dup_raw, &mut fd_props) }?;
                type_bits &= fd_props.memory_type_bits;
            }

            // Try device-local first, then fall back to any matching memory type.
            let memory_type_index = unsafe {
                device::find_memory_type_index(
                    instance,
                    physical_device,
                    type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )
                .or_else(|_| {
                    device::find_memory_type_index(
                        instance,
                        physical_device,
                        type_bits,
                        vk::MemoryPropertyFlags::empty(),
                    )
                })
            }?;

            let mut import_info = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(vk_kind)
                .fd(dup_raw);
            let mut alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(allocation_size)
                .memory_type_index(memory_type_index)
                .push_next(&mut import_info);
            if use_dedicated {
                alloc_info = alloc_info.push_next(&mut dedicated_info);
            }

            // On success, Vulkan takes ownership of `dup_raw`, so disarm `owned_dup`.
            // On error, `owned_dup` drops and closes `dup_raw` automatically.
            let memory = unsafe { device.allocate_memory(&alloc_info, None) }?;
            let _ = owned_dup.into_raw_fd();
            Ok(memory)
        }
        #[cfg(windows)]
        RawMemoryHandle::Win32OpaqueNt(h)
        | RawMemoryHandle::Win32OpaqueKmt(h)
        | RawMemoryHandle::D3D12ResourceNt(h)
        | RawMemoryHandle::D3D12HeapNt(h)
        | RawMemoryHandle::D3D11TextureNt(h) => {
            let mut type_bits = mem_reqs.memory_type_bits;
            if !desc.handle.is_driver_opaque() {
                let ext = ash::khr::external_memory_win32::Device::new(instance, device);
                let mut h_props = vk::MemoryWin32HandlePropertiesKHR::default();
                unsafe {
                    ext.get_memory_win32_handle_properties(vk_kind, h.as_raw(), &mut h_props)
                }?;
                type_bits &= h_props.memory_type_bits;
            }

            let memory_type_index = unsafe {
                device::find_memory_type_index(
                    instance,
                    physical_device,
                    type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )
                .or_else(|_| {
                    device::find_memory_type_index(
                        instance,
                        physical_device,
                        type_bits,
                        vk::MemoryPropertyFlags::empty(),
                    )
                })
            }?;

            let mut import_info = vk::ImportMemoryWin32HandleInfoKHR::default()
                .handle_type(vk_kind)
                .handle(h.as_raw());
            let mut alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(allocation_size)
                .memory_type_index(memory_type_index)
                .push_next(&mut import_info);
            if use_dedicated {
                alloc_info = alloc_info.push_next(&mut dedicated_info);
            }

            // On Windows, Vulkan does NOT take ownership of the Win32 HANDLE.
            let memory = unsafe { device.allocate_memory(&alloc_info, None) }?;
            Ok(memory)
        }
        other => {
            let _ = (use_dedicated, dedicated_info, allocation_size, vk_kind);
            Err(Error::UnsupportedMemoryHandleKind(other.kind()))
        }
    }
}
