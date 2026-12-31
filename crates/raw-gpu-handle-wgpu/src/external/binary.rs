use super::{Api, Device, Error, Queue, SemaphorePoint};
use ash::vk;
use raw_gpu_handle::{Semaphore, vulkan::SemaphoreTransfer};
use raw_gpu_handle_ash::{SEMAPHORE_EXTENSION, SEMAPHORE_KIND};

/// Owns the Vulkan semaphore for a single submission. Keep this value while
/// doing other work. Dropping it waits for this submission and may run wgpu
/// callbacks. Do not drop inside a callback or while holding a HAL guard.
#[must_use = "dropping the pending submission waits for GPU completion"]
pub struct PendingSubmission {
    device: wgpu::Device,
    index: wgpu::SubmissionIndex,
    semaphore: vk::Semaphore,
}

impl PendingSubmission {
    pub fn index(&self) -> wgpu::SubmissionIndex {
        self.index.clone()
    }

    /// Block for this submission and release its semaphore. If completion
    /// cannot be confirmed the native handle is left for device teardown.
    pub fn finish(mut self) -> Result<(), wgpu::PollError> {
        self.complete()
    }

    fn complete(&mut self) -> Result<(), wgpu::PollError> {
        let semaphore = std::mem::replace(&mut self.semaphore, vk::Semaphore::null());
        if semaphore != vk::Semaphore::null() {
            self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(self.index()),
                timeout: None,
            })?;
            // No other local submission refers to this native semaphore.
            if let Some(hal) = unsafe { self.device.as_hal::<Api>() } {
                unsafe { hal.raw_device().destroy_semaphore(semaphore, None) }
            }
        }
        Ok(())
    }
}
impl Drop for PendingSubmission {
    fn drop(&mut self) {
        let _ = self.complete();
    }
}

impl Device<'_> {
    /// Submit commands with a fresh binary signal and export its payload.
    /// No CPU wait occurs until the guard is finished or dropped.
    ///
    /// # Safety
    /// The queue must belong to this live device. Serialize submissions and
    /// callbacks as required by [Queue::submit_synced]. Keep the device live
    /// through guard completion. Arrange at most one wait for the payload.
    /// This does not release queue ownership of any resource.
    pub unsafe fn signal_binary(
        &self,
        queue: &wgpu::Queue,
        commands: impl IntoIterator<Item = wgpu::CommandBuffer>,
    ) -> Result<(SemaphoreTransfer, PendingSubmission), Error> {
        let (payload, pending) = unsafe { self.binary_submission(queue, commands, None) }?;
        Ok((payload.expect("signal creates a payload"), pending))
    }

    /// Consume a binary payload and gate all commands on its signal.
    ///
    /// # Safety
    /// Supply an authentic binary transfer with one previously submitted
    /// signal and no other waits. The queue must belong to this live device.
    /// Follow [Queue::submit_synced] and ensure forward progress. Keep the
    /// device live through guard completion. Perform any required resource
    /// acquisition and layout transitions separately.
    pub unsafe fn wait_binary(
        &self,
        queue: &wgpu::Queue,
        commands: impl IntoIterator<Item = wgpu::CommandBuffer>,
        transfer: SemaphoreTransfer,
    ) -> Result<PendingSubmission, Error> {
        if transfer.descriptor.1 != Semaphore::Binary {
            return Err(Error::BinaryUnsupported);
        }
        let (_, pending) = unsafe { self.binary_submission(queue, commands, Some(transfer)) }?;
        Ok(pending)
    }

    unsafe fn binary_submission(
        &self,
        queue: &wgpu::Queue,
        commands: impl IntoIterator<Item = wgpu::CommandBuffer>,
        incoming: Option<SemaphoreTransfer>,
    ) -> Result<(Option<SemaphoreTransfer>, PendingSubmission), Error> {
        let commands: Vec<_> = commands.into_iter().collect();
        let hal = unsafe { self.0.as_hal::<Api>() }.ok_or(Error::Unsupported)?;
        if !hal
            .enabled_device_extensions()
            .contains(&SEMAPHORE_EXTENSION)
        {
            return Err(Error::BinaryUnsupported);
        }
        let raw = hal.raw_device();
        let signal = incoming.is_none();
        let required = if signal {
            vk::ExternalSemaphoreFeatureFlags::EXPORTABLE
        } else {
            vk::ExternalSemaphoreFeatureFlags::IMPORTABLE
        };
        let (semaphore, payload) = self.with_ash(|device| unsafe {
            if !device
                .semaphore_capabilities(Semaphore::Binary)
                .contains(required)
            {
                return Err(Error::BinaryUnsupported);
            }
            let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(SEMAPHORE_KIND);
            let mut info = vk::SemaphoreCreateInfo::default();
            if signal {
                info = info.push_next(&mut export)
            }
            let semaphore = raw
                .create_semaphore(&info, None)
                .map_err(raw_gpu_handle_ash::Error::from)?;
            let result = match incoming {
                None => device
                    .export_semaphore(semaphore, Semaphore::Binary)
                    .map(Some),
                Some(t) => device.import_semaphore(semaphore, t).map(|_| None),
            };
            match result {
                Ok(payload) => Ok((semaphore, payload)),
                Err(err) => {
                    raw.destroy_semaphore(semaphore, None);
                    Err(err.into())
                }
            }
        })??;
        let points = [SemaphorePoint {
            handle: semaphore,
            payload: Semaphore::Binary,
        }];
        let (waits, signals): (&[_], &[_]) = if signal {
            (&[], &points)
        } else {
            (&points, &[])
        };
        // If submit unwinds, completion is uncertain. Avoid freeing an
        // in-flight object. A normal rejection never reached the queue.
        let index = match unsafe { Queue(queue).submit_synced(commands, waits, signals) } {
            Ok(index) => index,
            Err(error) => {
                unsafe { raw.destroy_semaphore(semaphore, None) }
                return Err(error.into());
            }
        };
        Ok((
            payload,
            PendingSubmission {
                device: self.0.clone(),
                index,
                semaphore,
            },
        ))
    }
}
