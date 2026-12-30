//! Exportable and imported Vulkan (`ash`) timeline and binary semaphores.

use crate::os_handle::OwnedOsHandle;
use crate::{Error, conv, device};
use ash::vk;
use raw_gpu_handle::{
    DeviceId, HandleError, HasDeviceId, HasRawSyncHandle, RawSyncHandle, SyncDescriptor,
    SyncHandleKind, SyncKind,
};

/// A Vulkan semaphore created with external export support.
pub struct ExportedSemaphore {
    #[cfg(unix)]
    instance: ash::Instance,
    device: ash::Device,
    semaphore: vk::Semaphore,
    _os_handle: Option<OwnedOsHandle>,
    descriptor: SyncDescriptor,
}

impl std::fmt::Debug for ExportedSemaphore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExportedSemaphore")
            .field("semaphore", &self.semaphore)
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl ExportedSemaphore {
    /// Creates an exportable Vulkan semaphore (timeline or binary) and exports
    /// its OS handle immediately for permanent handle types (`OpaqueFd`,
    /// `Win32OpaqueNt`, `D3D12FenceNt`).
    ///
    /// For `SyncHandleKind::SyncFd` (temporary transference), create a binary
    /// semaphore with `SyncHandleKind::SyncFd` and call `export_sync_fd` after
    /// submitting a signal operation.
    ///
    /// # Safety
    /// - `instance`, `physical_device`, and `device` must be valid Vulkan handles.
    /// - The required external semaphore extension (and timeline semaphore feature
    ///   for [`SyncKind::Timeline`]) must be enabled on `device`.
    pub unsafe fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        kind: SyncKind,
        handle_kind: SyncHandleKind,
    ) -> Result<Self, Error> {
        if handle_kind == SyncHandleKind::SyncFd && matches!(kind, SyncKind::Timeline { .. }) {
            return Err(Error::InvalidDescriptor(
                "SYNC_FD only supports binary semaphores, not timeline semaphores",
            ));
        }

        let vk_handle_type = conv::sync_handle_kind_to_vk(handle_kind)?;
        let mut export_info =
            vk::ExportSemaphoreCreateInfo::default().handle_types(vk_handle_type);
        let mut type_info = match kind {
            SyncKind::Timeline { initial_value } => vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(initial_value),
            SyncKind::Binary => {
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::BINARY)
            }
        };

        let mut create_info = vk::SemaphoreCreateInfo::default().push_next(&mut export_info);
        if matches!(kind, SyncKind::Timeline { .. }) {
            create_info = create_info.push_next(&mut type_info);
        }

        let semaphore = unsafe { device.create_semaphore(&create_info, None) }?;
        let dev_id = unsafe { device::device_id(instance, physical_device) };

        let (os_handle, raw_handle) =
            match unsafe { export_semaphore_handle(instance, device, semaphore, handle_kind) } {
                Ok(pair) => pair,
                Err(e) => {
                    unsafe { device.destroy_semaphore(semaphore, None) };
                    return Err(e);
                }
            };

        let descriptor = SyncDescriptor {
            handle: raw_handle,
            device_id: dev_id,
            kind,
        };

        Ok(Self {
            #[cfg(unix)]
            instance: instance.clone(),
            device: device.clone(),
            semaphore,
            _os_handle: Some(os_handle),
            descriptor,
        })
    }

    /// Exports a fresh Linux `sync_file` (`SYNC_FD`) from a signaled binary
    /// semaphore.
    ///
    /// # Safety
    /// The semaphore must have a pending or completed signal operation on a queue
    /// and have been created with `SYNC_FD` export enabled.
    #[cfg(unix)]
    pub unsafe fn export_sync_fd(&self) -> Result<(OwnedOsHandle, SyncDescriptor), Error> {
        let (owned, raw_handle) = unsafe {
            export_semaphore_handle(
                &self.instance,
                &self.device,
                self.semaphore,
                SyncHandleKind::SyncFd,
            )
        }?;
        Ok((
            owned,
            SyncDescriptor::binary(raw_handle, self.descriptor.device_id),
        ))
    }

    /// Returns the underlying `vk::Semaphore`.
    #[inline]
    pub fn semaphore(&self) -> vk::Semaphore {
        self.semaphore
    }

    /// Returns the [`SyncDescriptor`] to share with another API or device.
    #[inline]
    pub fn descriptor(&self) -> SyncDescriptor {
        self.descriptor
    }

    /// Queries the current 64-bit counter value of a timeline semaphore.
    pub fn counter_value(&self) -> Result<u64, Error> {
        Ok(unsafe { self.device.get_semaphore_counter_value(self.semaphore) }?)
    }

    /// Signals a timeline semaphore from the host to `value`.
    pub fn signal_host(&self, value: u64) -> Result<(), Error> {
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(self.semaphore)
            .value(value);
        Ok(unsafe { self.device.signal_semaphore(&info) }?)
    }

    /// Waits on the host until a timeline semaphore reaches at least `value`.
    pub fn wait_host(&self, value: u64, timeout_ns: u64) -> Result<(), Error> {
        let sems = [self.semaphore];
        let vals = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        Ok(unsafe { self.device.wait_semaphores(&info, timeout_ns) }?)
    }
}

impl HasDeviceId for ExportedSemaphore {
    #[inline]
    fn device_id(&self) -> DeviceId {
        self.descriptor.device_id
    }
}

impl HasRawSyncHandle for ExportedSemaphore {
    #[inline]
    fn raw_sync_handle(&self) -> Result<RawSyncHandle, HandleError> {
        Ok(self.descriptor.handle)
    }
}

impl Drop for ExportedSemaphore {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_semaphore(self.semaphore, None);
        }
    }
}

/// A Vulkan semaphore imported from a [`SyncDescriptor`].
pub struct ImportedSemaphore {
    device: ash::Device,
    semaphore: vk::Semaphore,
    descriptor: SyncDescriptor,
    owned: bool,
}

impl std::fmt::Debug for ImportedSemaphore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImportedSemaphore")
            .field("semaphore", &self.semaphore)
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl ImportedSemaphore {
    /// Imports an external semaphore described by `desc` into `device`.
    ///
    /// On Unix, duplicates the POSIX FD first so the caller's handle remains
    /// valid.
    ///
    /// # Safety
    /// - `instance`, `physical_device`, and `device` must be valid Vulkan handles.
    /// - `desc` must reference a live external semaphore/fence handle.
    pub unsafe fn import(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        desc: &SyncDescriptor,
    ) -> Result<Self, Error> {
        let target_id = unsafe { device::device_id(instance, physical_device) };
        let is_opaque = matches!(
            desc.handle,
            RawSyncHandle::OpaqueFd(_) | RawSyncHandle::Win32OpaqueNt(_)
        );
        let compatible = if is_opaque {
            target_id.is_same_driver(&desc.device_id)
        } else {
            target_id.is_same_device(&desc.device_id)
        };
        if !compatible {
            return Err(Error::IncompatibleDevice);
        }

        let mut type_info = match desc.kind {
            SyncKind::Timeline { initial_value } => vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(initial_value),
            SyncKind::Binary => {
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::BINARY)
            }
        };
        let mut create_info = vk::SemaphoreCreateInfo::default();
        if matches!(desc.kind, SyncKind::Timeline { .. }) {
            create_info = create_info.push_next(&mut type_info);
        }
        let semaphore = unsafe { device.create_semaphore(&create_info, None) }?;

        let vk_handle_type = conv::sync_handle_kind_to_vk(desc.handle.kind())?;

        let import_res: Result<(), Error> = match desc.handle {
            #[cfg(unix)]
            RawSyncHandle::OpaqueFd(fd) | RawSyncHandle::SyncFd(fd) => {
                use std::os::fd::{AsRawFd, IntoRawFd};
                let owned_dup = crate::os_handle::dup_fd(fd)?;
                let dup_raw = owned_dup.as_raw_fd();
                let flags = if matches!(desc.handle, RawSyncHandle::SyncFd(_)) {
                    vk::SemaphoreImportFlags::TEMPORARY
                } else {
                    vk::SemaphoreImportFlags::empty()
                };
                let ext = ash::khr::external_semaphore_fd::Device::new(instance, device);
                let info = vk::ImportSemaphoreFdInfoKHR::default()
                    .semaphore(semaphore)
                    .flags(flags)
                    .handle_type(vk_handle_type)
                    .fd(dup_raw);
                unsafe { ext.import_semaphore_fd(&info) }?;
                let _ = owned_dup.into_raw_fd();
                Ok(())
            }
            #[cfg(windows)]
            RawSyncHandle::Win32OpaqueNt(h) | RawSyncHandle::D3D12FenceNt(h) => {
                let ext = ash::khr::external_semaphore_win32::Device::new(instance, device);
                let info = vk::ImportSemaphoreWin32HandleInfoKHR::default()
                    .semaphore(semaphore)
                    .handle_type(vk_handle_type)
                    .handle(h.as_raw());
                unsafe { ext.import_semaphore_win32_handle(&info) }?;
                Ok(())
            }
            other => {
                let _ = vk_handle_type;
                Err(Error::UnsupportedSyncHandleKind(other.kind()))
            }
        };

        if let Err(e) = import_res {
            unsafe { device.destroy_semaphore(semaphore, None) };
            return Err(e);
        }

        Ok(Self {
            device: device.clone(),
            semaphore,
            descriptor: *desc,
            owned: true,
        })
    }

    /// Returns the imported `vk::Semaphore`.
    #[inline]
    pub fn semaphore(&self) -> vk::Semaphore {
        self.semaphore
    }

    /// Returns the descriptor this semaphore was imported from.
    #[inline]
    pub fn descriptor(&self) -> SyncDescriptor {
        self.descriptor
    }

    /// Queries the current 64-bit counter value of a timeline semaphore.
    pub fn counter_value(&self) -> Result<u64, Error> {
        Ok(unsafe { self.device.get_semaphore_counter_value(self.semaphore) }?)
    }

    /// Signals a timeline semaphore from the host to `value`.
    pub fn signal_host(&self, value: u64) -> Result<(), Error> {
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(self.semaphore)
            .value(value);
        Ok(unsafe { self.device.signal_semaphore(&info) }?)
    }

    /// Waits on the host until a timeline semaphore reaches at least `value`.
    pub fn wait_host(&self, value: u64, timeout_ns: u64) -> Result<(), Error> {
        let sems = [self.semaphore];
        let vals = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        Ok(unsafe { self.device.wait_semaphores(&info, timeout_ns) }?)
    }

    /// Consumes this wrapper and returns the raw `vk::Semaphore` without
    /// destroying it.
    #[inline]
    pub fn into_raw(mut self) -> vk::Semaphore {
        self.owned = false;
        self.semaphore
    }
}

impl Drop for ImportedSemaphore {
    fn drop(&mut self) {
        if self.owned {
            unsafe {
                self.device.destroy_semaphore(self.semaphore, None);
            }
        }
    }
}

unsafe fn export_semaphore_handle(
    instance: &ash::Instance,
    device: &ash::Device,
    semaphore: vk::Semaphore,
    kind: SyncHandleKind,
) -> Result<(OwnedOsHandle, RawSyncHandle), Error> {
    let vk_kind = conv::sync_handle_kind_to_vk(kind)?;
    match kind {
        #[cfg(unix)]
        SyncHandleKind::OpaqueFd | SyncHandleKind::SyncFd => {
            let ext = ash::khr::external_semaphore_fd::Device::new(instance, device);
            let info = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(vk_kind);
            let raw_fd = unsafe { ext.get_semaphore_fd(&info) }?;
            let owned = unsafe { OwnedOsHandle::from_raw_fd(raw_fd) }?;
            let raw_handle = owned.as_sync_handle(kind)?;
            Ok((owned, raw_handle))
        }
        #[cfg(windows)]
        SyncHandleKind::Win32OpaqueNt | SyncHandleKind::D3D12FenceNt => {
            let ext = ash::khr::external_semaphore_win32::Device::new(instance, device);
            let info = vk::SemaphoreGetWin32HandleInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(vk_kind);
            let raw_h = unsafe { ext.get_semaphore_win32_handle(&info) }?;
            let owned = OwnedOsHandle::from_raw_win32(raw_h)?;
            let raw_handle = owned.as_sync_handle(kind)?;
            Ok((owned, raw_handle))
        }
        _ => {
            let _ = (instance, device, semaphore, vk_kind);
            Err(Error::UnsupportedSyncHandleKind(kind))
        }
    }
}
