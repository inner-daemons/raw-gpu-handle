//! External GPU synchronization primitives (timeline semaphores, D3D12 fences,
//! and binary semaphores) for `wgpu::Device` / `wgpu::Queue`.

use crate::Error;
use raw_gpu_handle::{
    DeviceId, HandleError, HasDeviceId, HasRawSyncHandle, RawSyncHandle, SyncDescriptor,
    SyncHandleKind, SyncKind,
};

enum SyncInner {
    VulkanExported(Box<raw_gpu_handle_ash::ExportedSemaphore>),
    VulkanImported(Box<raw_gpu_handle_ash::ImportedSemaphore>),
    #[cfg(windows)]
    D3d12Exported(raw_gpu_handle_d3d12::ExportedD3d12Fence),
    #[cfg(windows)]
    D3d12Imported {
        fence: windows::Win32::Graphics::Direct3D12::ID3D12Fence,
        descriptor: SyncDescriptor,
    },
}

impl std::fmt::Debug for SyncInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::VulkanExported(s) => f.debug_tuple("VulkanExported").field(s).finish(),
            Self::VulkanImported(s) => f.debug_tuple("VulkanImported").field(s).finish(),
            #[cfg(windows)]
            Self::D3d12Exported(s) => f.debug_tuple("D3d12Exported").field(s).finish(),
            #[cfg(windows)]
            Self::D3d12Imported { descriptor, .. } => f
                .debug_struct("D3d12Imported")
                .field("descriptor", descriptor)
                .finish(),
        }
    }
}

/// An external GPU semaphore / fence bound to a [`wgpu::Device`] that can be
/// signaled or waited on from the `wgpu` queue or from the host.
#[derive(Debug)]
pub struct ExternalSemaphore {
    inner: SyncInner,
}

impl ExternalSemaphore {
    /// Creates an exportable external semaphore/fence on `device`.
    pub fn create_exportable(
        device: &wgpu::Device,
        kind: SyncKind,
        handle_kind: SyncHandleKind,
    ) -> Result<Self, Error> {
        unsafe {
            if let Some(hal_dev) = device.as_hal::<wgpu::hal::vulkan::Api>() {
                let sem = raw_gpu_handle_ash::ExportedSemaphore::new(
                    hal_dev.shared_instance().raw_instance(),
                    hal_dev.raw_physical_device(),
                    hal_dev.raw_device(),
                    kind,
                    handle_kind,
                )?;
                return Ok(Self {
                    inner: SyncInner::VulkanExported(Box::new(sem)),
                });
            }

            #[cfg(windows)]
            if let Some(hal_dev) = device.as_hal::<wgpu::hal::dx12::Api>() {
                if handle_kind != SyncHandleKind::D3D12FenceNt {
                    return Err(Error::UnsupportedSyncHandleKind(handle_kind));
                }
                let initial_value = match kind {
                    SyncKind::Timeline { initial_value } => initial_value,
                    SyncKind::Binary => {
                        return Err(Error::InvalidDescriptor(
                            "D3D12 shared fences only support SyncKind::Timeline",
                        ));
                    }
                };
                let fence = raw_gpu_handle_d3d12::ExportedD3d12Fence::new(
                    hal_dev.raw_device(),
                    initial_value,
                )?;
                return Ok(Self {
                    inner: SyncInner::D3d12Exported(fence),
                });
            }
        }
        Err(Error::UnsupportedBackend)
    }

    /// Imports an external semaphore/fence described by `desc` into `device`.
    ///
    /// # Safety
    /// `desc` must reference a live, compatible external synchronization handle.
    pub unsafe fn import(device: &wgpu::Device, desc: &SyncDescriptor) -> Result<Self, Error> {
        unsafe {
            if let Some(hal_dev) = device.as_hal::<wgpu::hal::vulkan::Api>() {
                let sem = raw_gpu_handle_ash::ImportedSemaphore::import(
                    hal_dev.shared_instance().raw_instance(),
                    hal_dev.raw_physical_device(),
                    hal_dev.raw_device(),
                    desc,
                )?;
                return Ok(Self {
                    inner: SyncInner::VulkanImported(Box::new(sem)),
                });
            }

            #[cfg(windows)]
            if let Some(hal_dev) = device.as_hal::<wgpu::hal::dx12::Api>() {
                let fence = raw_gpu_handle_d3d12::import_fence(hal_dev.raw_device(), desc)?;
                return Ok(Self {
                    inner: SyncInner::D3d12Imported {
                        fence,
                        descriptor: *desc,
                    },
                });
            }
        }
        Err(Error::UnsupportedBackend)
    }

    /// Returns the [`SyncDescriptor`] for this primitive.
    pub fn descriptor(&self) -> SyncDescriptor {
        match &self.inner {
            SyncInner::VulkanExported(s) => s.descriptor(),
            SyncInner::VulkanImported(s) => s.descriptor(),
            #[cfg(windows)]
            SyncInner::D3d12Exported(f) => f.descriptor(),
            #[cfg(windows)]
            SyncInner::D3d12Imported { descriptor, .. } => *descriptor,
        }
    }

    /// Enqueues a GPU-side signal of `value` on `device`'s underlying queue
    /// (for binary semaphores, `value` is ignored).
    pub fn signal_on_queue(&self, device: &wgpu::Device, value: u64) -> Result<(), Error> {
        match &self.inner {
            SyncInner::VulkanExported(s) => unsafe {
                vulkan_queue_signal(device, s.semaphore(), s.descriptor().kind, value)
            },
            SyncInner::VulkanImported(s) => unsafe {
                vulkan_queue_signal(device, s.semaphore(), s.descriptor().kind, value)
            },
            #[cfg(windows)]
            SyncInner::D3d12Exported(f) => unsafe { d3d12_queue_signal(device, f.fence(), value) },
            #[cfg(windows)]
            SyncInner::D3d12Imported { fence, .. } => unsafe {
                d3d12_queue_signal(device, fence, value)
            },
        }
    }

    /// Enqueues a GPU-side wait for `value` on `device`'s underlying queue
    /// before subsequent work on that queue executes.
    pub fn wait_on_queue(&self, device: &wgpu::Device, value: u64) -> Result<(), Error> {
        match &self.inner {
            SyncInner::VulkanExported(s) => unsafe {
                vulkan_queue_wait(device, s.semaphore(), s.descriptor().kind, value)
            },
            SyncInner::VulkanImported(s) => unsafe {
                vulkan_queue_wait(device, s.semaphore(), s.descriptor().kind, value)
            },
            #[cfg(windows)]
            SyncInner::D3d12Exported(f) => unsafe { d3d12_queue_wait(device, f.fence(), value) },
            #[cfg(windows)]
            SyncInner::D3d12Imported { fence, .. } => unsafe {
                d3d12_queue_wait(device, fence, value)
            },
        }
    }

    /// Queries the current 64-bit timeline counter value.
    pub fn counter_value(&self) -> Result<u64, Error> {
        match &self.inner {
            SyncInner::VulkanExported(s) => Ok(s.counter_value()?),
            SyncInner::VulkanImported(s) => Ok(s.counter_value()?),
            #[cfg(windows)]
            SyncInner::D3d12Exported(f) => Ok(unsafe { f.fence().GetCompletedValue() }),
            #[cfg(windows)]
            SyncInner::D3d12Imported { fence, .. } => Ok(unsafe { fence.GetCompletedValue() }),
        }
    }

    /// Signals a timeline semaphore/fence from the CPU host to `value`.
    pub fn signal_host(&self, value: u64) -> Result<(), Error> {
        match &self.inner {
            SyncInner::VulkanExported(s) => Ok(s.signal_host(value)?),
            SyncInner::VulkanImported(s) => Ok(s.signal_host(value)?),
            #[cfg(windows)]
            SyncInner::D3d12Exported(f) => Ok(unsafe { f.fence().Signal(value)? }),
            #[cfg(windows)]
            SyncInner::D3d12Imported { fence, .. } => Ok(unsafe { fence.Signal(value)? }),
        }
    }

    /// Blocks the current thread until a timeline semaphore/fence reaches at
    /// least `value`, or until `timeout_ns` nanoseconds elapse.
    pub fn wait_host(&self, value: u64, timeout_ns: u64) -> Result<(), Error> {
        match &self.inner {
            SyncInner::VulkanExported(s) => Ok(s.wait_host(value, timeout_ns)?),
            SyncInner::VulkanImported(s) => Ok(s.wait_host(value, timeout_ns)?),
            #[cfg(windows)]
            SyncInner::D3d12Exported(f) => d3d12_wait_host(f.fence(), value, timeout_ns),
            #[cfg(windows)]
            SyncInner::D3d12Imported { fence, .. } => d3d12_wait_host(fence, value, timeout_ns),
        }
    }
}

impl HasDeviceId for ExternalSemaphore {
    fn device_id(&self) -> DeviceId {
        self.descriptor().device_id
    }
}

impl HasRawSyncHandle for ExternalSemaphore {
    fn raw_sync_handle(&self) -> Result<RawSyncHandle, HandleError> {
        Ok(self.descriptor().handle)
    }
}

unsafe fn vulkan_queue_signal(
    device: &wgpu::Device,
    semaphore: ash::vk::Semaphore,
    kind: SyncKind,
    value: u64,
) -> Result<(), Error> {
    use ash::vk;

    let hal_dev = unsafe { device.as_hal::<wgpu::hal::vulkan::Api>() }
        .ok_or(Error::UnsupportedBackend)?;
    let sems = [semaphore];
    let vals = [value];
    let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
    let mut submit_info = vk::SubmitInfo::default().signal_semaphores(&sems);
    if matches!(kind, SyncKind::Timeline { .. }) {
        submit_info = submit_info.push_next(&mut timeline_info);
    }
    unsafe {
        hal_dev
            .raw_device()
            .queue_submit(hal_dev.raw_queue(), &[submit_info], vk::Fence::null())
    }
    .map_err(raw_gpu_handle_ash::Error::from)?;
    Ok(())
}

unsafe fn vulkan_queue_wait(
    device: &wgpu::Device,
    semaphore: ash::vk::Semaphore,
    kind: SyncKind,
    value: u64,
) -> Result<(), Error> {
    use ash::vk;

    let hal_dev = unsafe { device.as_hal::<wgpu::hal::vulkan::Api>() }
        .ok_or(Error::UnsupportedBackend)?;
    let sems = [semaphore];
    let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
    let vals = [value];
    let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&vals);
    let mut submit_info = vk::SubmitInfo::default()
        .wait_semaphores(&sems)
        .wait_dst_stage_mask(&stages);
    if matches!(kind, SyncKind::Timeline { .. }) {
        submit_info = submit_info.push_next(&mut timeline_info);
    }
    unsafe {
        hal_dev
            .raw_device()
            .queue_submit(hal_dev.raw_queue(), &[submit_info], vk::Fence::null())
    }
    .map_err(raw_gpu_handle_ash::Error::from)?;
    Ok(())
}

#[cfg(windows)]
unsafe fn d3d12_queue_signal(
    device: &wgpu::Device,
    fence: &windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    value: u64,
) -> Result<(), Error> {
    let hal_dev =
        unsafe { device.as_hal::<wgpu::hal::dx12::Api>() }.ok_or(Error::UnsupportedBackend)?;
    unsafe { hal_dev.raw_queue().Signal(fence, value)? };
    Ok(())
}

#[cfg(windows)]
unsafe fn d3d12_queue_wait(
    device: &wgpu::Device,
    fence: &windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    value: u64,
) -> Result<(), Error> {
    let hal_dev =
        unsafe { device.as_hal::<wgpu::hal::dx12::Api>() }.ok_or(Error::UnsupportedBackend)?;
    unsafe { hal_dev.raw_queue().Wait(fence, value)? };
    Ok(())
}

#[cfg(windows)]
fn d3d12_wait_host(
    fence: &windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    value: u64,
    timeout_ns: u64,
) -> Result<(), Error> {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

    if unsafe { fence.GetCompletedValue() } >= value {
        return Ok(());
    }
    let event = unsafe { CreateEventW(None, false, false, None)? };
    let res = unsafe { fence.SetEventOnCompletion(value, event) };
    if let Err(e) = res {
        unsafe {
            let _ = CloseHandle(event);
        }
        return Err(e.into());
    }
    let ms = if timeout_ns == u64::MAX {
        INFINITE
    } else {
        (timeout_ns / 1_000_000).min((INFINITE - 1) as u64) as u32
    };
    unsafe {
        WaitForSingleObject(event, ms);
        let _ = CloseHandle(event);
    }
    Ok(())
}
