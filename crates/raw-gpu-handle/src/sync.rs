//! Synchronization primitive descriptors (timeline semaphores, D3D12 fences,
//! Metal shared events, and Linux `sync_file` binary fences).

use crate::{DeviceId, RawSyncHandle};

/// Synchronization primitive model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SyncKind {
    /// Monotonically increasing 64-bit counter primitive (Vulkan timeline
    /// semaphore, D3D12 `ID3D12Fence`, CUDA timeline semaphore, Metal
    /// `MTLSharedEvent`).
    ///
    /// Preferred for cross-API synchronization because it avoids binary
    /// signal/wait pairing hazards and supports out-of-order submission.
    Timeline {
        /// Initial counter value when the primitive was created.
        initial_value: u64,
    },
    /// One-shot binary fence/semaphore (such as Linux `SYNC_FD` / `sync_file`
    /// commonly paired with DMA-BUF frames and KMS scanout).
    Binary,
}

/// Complete description needed to import an external GPU synchronization
/// primitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SyncDescriptor {
    /// Platform handle to the external semaphore / fence.
    pub handle: RawSyncHandle,
    /// Physical device / driver that created the primitive.
    pub device_id: DeviceId,
    /// Timeline vs binary synchronization semantics.
    pub kind: SyncKind,
}

impl SyncDescriptor {
    /// Creates a descriptor for a timeline semaphore / fence.
    #[inline]
    pub const fn timeline(handle: RawSyncHandle, device_id: DeviceId, initial_value: u64) -> Self {
        Self {
            handle,
            device_id,
            kind: SyncKind::Timeline { initial_value },
        }
    }

    /// Creates a descriptor for a binary semaphore / `sync_file`.
    #[inline]
    pub const fn binary(handle: RawSyncHandle, device_id: DeviceId) -> Self {
        Self {
            handle,
            device_id,
            kind: SyncKind::Binary,
        }
    }
}
