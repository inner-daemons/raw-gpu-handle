use ash::vk;
use raw_gpu_handle::Semaphore;
use wgpu::hal::vulkan::Api;

/// A borrowed Vulkan semaphore and the payload to wait for or signal.
/// The caller retains ownership until the submission has completed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SemaphorePoint {
    pub handle: vk::Semaphore,
    pub payload: Semaphore,
}
impl SemaphorePoint {
    fn value(self) -> Option<u64> {
        match self.payload {
            Semaphore::Binary => None,
            Semaphore::Timeline(n) => Some(n),
        }
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SubmitError {
    #[error("expected a Vulkan queue")]
    Backend,
    #[error("null, repeated or incompatible semaphore point")]
    InvalidPoint,
    #[error("wgpu did not submit the command buffers")]
    Rejected,
}

fn validate(waits: &[SemaphorePoint], signals: &[SemaphorePoint]) -> Result<(), SubmitError> {
    for list in [waits, signals] {
        for (i, p) in list.iter().enumerate() {
            if p.handle == vk::Semaphore::null() || list[..i].iter().any(|q| q.handle == p.handle) {
                return Err(SubmitError::InvalidPoint);
            }
        }
    }
    for signal in signals {
        if let Some(wait) = waits.iter().find(|p| p.handle == signal.handle) {
            match (wait.value(), signal.value()) {
                (Some(a), Some(b)) if a < b => {}
                _ => return Err(SubmitError::InvalidPoint),
            }
        }
    }
    Ok(())
}

// If wgpu rejects a submission or unwinds before the HAL consumes the
// pending lists, those semaphores must not affect a later submission.
struct Staged<'a> {
    queue: &'a wgpu::hal::vulkan::Queue,
    waits: &'a [SemaphorePoint],
    signals: &'a [SemaphorePoint],
}
impl Drop for Staged<'_> {
    fn drop(&mut self) {
        for p in self.waits {
            self.queue.remove_wait_semaphore(p.handle);
        }
        for p in self.signals {
            self.queue.remove_signal_semaphore(p.handle);
        }
    }
}

/// Attach Vulkan synchronization to wgpu work without a host-side wait.
pub struct Queue<'a>(pub &'a wgpu::Queue);
impl Queue<'_> {
    /// Wait at TOP_OF_PIPE, execute the command buffers and signal on completion.
    /// Use the returned index to track completion before releasing native objects.
    /// Queue synchronization alone does not transfer resource ownership or layout.
    ///
    /// # Safety
    /// Serialize all submissions and native queue access, including callbacks,
    /// until this call returns. No other pending HAL waits/signals may refer to
    /// these handles. Each semaphore must be live on the queue's device with the
    /// declared type and features enabled. Respect Vulkan signal/wait ordering,
    /// payload aliases, timeline limits and forward progress. Keep semaphores
    /// alive until completion, including after a panic with uncertain submission.
    pub unsafe fn submit_synced(
        &self,
        commands: impl IntoIterator<Item = wgpu::CommandBuffer>,
        waits: &[SemaphorePoint],
        signals: &[SemaphorePoint],
    ) -> Result<wgpu::SubmissionIndex, SubmitError> {
        validate(waits, signals)?;
        // Drain user code before installing any pending synchronization.
        let commands: Vec<_> = commands.into_iter().collect();
        let hal = unsafe { self.0.as_hal::<Api>() }.ok_or(SubmitError::Backend)?;
        let _staged = Staged {
            queue: &hal,
            waits,
            signals,
        };
        for p in waits {
            hal.add_wait_semaphore(p.handle, p.value(), vk::PipelineStageFlags::TOP_OF_PIPE);
        }
        for p in signals {
            hal.add_signal_semaphore(p.handle, p.value());
        }
        self.0.submit(commands).ok_or(SubmitError::Rejected)
    }
}

// The caller owns exclusive queue access. The pool owns the command buffer
// and is destroyed on every exit after creation.
pub(super) unsafe fn submit_native(
    hal: &wgpu::hal::vulkan::Device,
    record: impl FnOnce(vk::CommandBuffer),
) -> Result<(), vk::Result> {
    struct Pool<'a>(&'a ash::Device, vk::CommandPool);
    impl Drop for Pool<'_> {
        fn drop(&mut self) {
            unsafe { self.0.destroy_command_pool(self.1, None) }
        }
    }
    let raw = hal.raw_device();
    unsafe {
        let pool = Pool(
            raw,
            raw.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(hal.queue_family_index()),
                None,
            )?,
        );
        let cmd = raw.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool.1)
                .command_buffer_count(1),
        )?[0];
        raw.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        record(cmd);
        raw.end_command_buffer(cmd)?;
        let queue = hal.raw_queue();
        let fence = raw.create_fence(&Default::default(), None)?;
        let result = raw
            .queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                fence,
            )
            .and_then(|()| {
                wait_for_completion(
                    || raw.wait_for_fences(&[fence], true, u64::MAX),
                    || raw.queue_wait_idle(queue),
                )
            });
        raw.destroy_fence(fence, None);
        result
    }
}

// Once submitted, the pool, fence and all resources borrowed by the caller
// must survive until completion or device loss. Both Vulkan waits can fail
// with an allocation error while the queue is still executing.
fn wait_for_completion(
    mut fence: impl FnMut() -> Result<(), vk::Result>,
    mut idle: impl FnMut() -> Result<(), vk::Result>,
) -> Result<(), vk::Result> {
    let mut first_error = Ok(());
    loop {
        match fence() {
            Ok(()) => return first_error,
            Err(vk::Result::TIMEOUT) => continue,
            Err(vk::Result::ERROR_DEVICE_LOST) => return Err(vk::Result::ERROR_DEVICE_LOST),
            Err(error) => first_error = first_error.and(Err(error)),
        }
        match idle() {
            Ok(()) => return first_error,
            Err(vk::Result::ERROR_DEVICE_LOST) => return Err(vk::Result::ERROR_DEVICE_LOST),
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(1)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;
    #[test]
    fn failed_idle_wait_does_not_release_pending_resources() {
        let mut waits = [
            Err(vk::Result::TIMEOUT),
            Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            Ok(()),
        ]
        .into_iter();
        let mut fallback = [Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)].into_iter();
        let result = wait_for_completion(|| waits.next().unwrap(), || fallback.next().unwrap());
        assert_eq!(result, Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        assert_eq!(waits.len(), 0);
        assert_eq!(fallback.len(), 0);
    }

    #[test]
    fn device_loss_ends_waits() {
        let lost = Err(vk::Result::ERROR_DEVICE_LOST);
        assert_eq!(wait_for_completion(|| lost, || unreachable!()), lost);
        assert_eq!(
            wait_for_completion(|| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY), || lost),
            lost
        );
    }

    #[test]
    fn checks_order_before_staging() {
        let point = |payload| SemaphorePoint {
            handle: vk::Semaphore::from_raw(1),
            payload,
        };
        let binary = point(Semaphore::Binary);
        let low = point(Semaphore::Timeline(3));
        let high = point(Semaphore::Timeline(4));
        assert!(validate(&[low], &[high]).is_ok());
        for (a, b) in [
            (high, low),
            (low, low),
            (binary, low),
            (low, binary),
            (binary, binary),
        ] {
            assert_eq!(validate(&[a], &[b]), Err(SubmitError::InvalidPoint));
        }
        assert!(validate(&[low, high], &[]).is_err());
        assert!(validate(&[], &[binary, binary]).is_err());
        assert!(
            validate(
                &[SemaphorePoint {
                    handle: vk::Semaphore::null(),
                    ..binary
                }],
                &[]
            )
            .is_err()
        );
    }
}
