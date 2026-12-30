use super::*;
use raw_gpu_handle::{Semaphore, vulkan::SemaphoreTransfer};

#[cfg(target_os = "linux")]
pub const SEMAPHORE_EXTENSION: &std::ffi::CStr = ash::khr::external_semaphore_fd::NAME;
#[cfg(windows)]
pub const SEMAPHORE_EXTENSION: &std::ffi::CStr = ash::khr::external_semaphore_win32::NAME;
#[cfg(target_os = "linux")]
pub const SEMAPHORE_KIND: vk::ExternalSemaphoreHandleTypeFlags =
    vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD;
#[cfg(windows)]
pub const SEMAPHORE_KIND: vk::ExternalSemaphoreHandleTypeFlags =
    vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32;

impl Device<'_> {
    /// Export a reference to a semaphore payload. The caller retains its semaphore.
    /// The timeline value is the intended wait point, not a query of current state.
    ///
    /// # Safety
    /// Enable SEMAPHORE_EXTENSION and any required timeline features. The semaphore
    /// must belong to this device, match the declared kind and be exportable with
    /// SEMAPHORE_KIND. Observe Vulkan's external synchronization and export limits.
    pub unsafe fn export_semaphore(
        &self,
        semaphore: vk::Semaphore,
        kind: Semaphore,
    ) -> Result<SemaphoreTransfer, Error> {
        if !unsafe { self.semaphore_capabilities(kind) }
            .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
        {
            return Err(Error::Unsupported);
        }
        #[cfg(target_os = "linux")]
        let handle = unsafe {
            let ext = ash::khr::external_semaphore_fd::Device::new(self.instance, self.raw);
            let info = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(SEMAPHORE_KIND);
            OwnedFd::from_raw_fd(ext.get_semaphore_fd(&info)?)
        };
        #[cfg(windows)]
        let handle = unsafe {
            let ext = ash::khr::external_semaphore_win32::Device::new(self.instance, self.raw);
            let info = vk::SemaphoreGetWin32HandleInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(SEMAPHORE_KIND);
            OwnedHandle::from_raw_handle(ext.get_semaphore_win32_handle(&info)? as _)
        };
        Ok(External {
            descriptor: (self.id(), kind),
            handle: Opaque(handle),
        })
    }

    /// Permanently replace the payload of an idle semaphore. No wait is submitted.
    ///
    /// # Safety
    /// Enable SEMAPHORE_EXTENSION. Supply an authentic compatible payload and
    /// a fresh semaphore of matching type on this device. Enable timeline features
    /// for timeline payloads. Exclude concurrent access during replacement and
    /// coordinate all waits, signals and lifetime with the producer.
    pub unsafe fn import_semaphore(
        &self,
        semaphore: vk::Semaphore,
        transfer: SemaphoreTransfer,
    ) -> Result<Semaphore, Error> {
        let (id, kind) = transfer.descriptor;
        if id != self.id() {
            return Err(Error::Incompatible);
        }
        if !unsafe { self.semaphore_capabilities(kind) }
            .contains(vk::ExternalSemaphoreFeatureFlags::IMPORTABLE)
        {
            return Err(Error::Unsupported);
        }
        let handle = transfer.handle.0;
        #[cfg(target_os = "linux")]
        unsafe {
            let ext = ash::khr::external_semaphore_fd::Device::new(self.instance, self.raw);
            let info = vk::ImportSemaphoreFdInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(SEMAPHORE_KIND)
                .fd(handle.as_raw_fd());
            ext.import_semaphore_fd(&info)?;
            let _ = handle.into_raw_fd();
        }
        #[cfg(windows)]
        unsafe {
            let ext = ash::khr::external_semaphore_win32::Device::new(self.instance, self.raw);
            let info = vk::ImportSemaphoreWin32HandleInfoKHR::default()
                .semaphore(semaphore)
                .handle_type(SEMAPHORE_KIND)
                .handle(handle.as_raw_handle() as _);
            ext.import_semaphore_win32_handle(&info)?;
        }
        Ok(kind)
    }
}

impl Device<'_> {
    /// Query the external handle capabilities independently for each type.
    /// This does not enable any extensions or device features.
    ///
    /// # Safety
    /// Timeline queries require Vulkan 1.2 or KHR_timeline_semaphore support.
    pub unsafe fn semaphore_capabilities(
        &self,
        kind: Semaphore,
    ) -> vk::ExternalSemaphoreFeatureFlags {
        let mut ty =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let mut query =
            vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(SEMAPHORE_KIND);
        if matches!(kind, Semaphore::Timeline(_)) {
            query = query.push_next(&mut ty)
        }
        let mut properties = vk::ExternalSemaphoreProperties::default();
        unsafe {
            self.instance
                .get_physical_device_external_semaphore_properties(
                    self.physical,
                    &query,
                    &mut properties,
                )
        };
        properties.external_semaphore_features
    }
}
