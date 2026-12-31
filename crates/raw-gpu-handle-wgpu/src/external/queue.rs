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

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;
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
