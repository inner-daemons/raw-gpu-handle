//! Backend-independent GPU resource exchange. No driver or runtime required.
//!
//! An [`External`] owns the transport object. A [`BorrowNative`] implementation
//! instead lends an API-specific object for local use under its owner's guard.
//! Neither mechanism establishes GPU execution order or memory visibility.
//!
//! # Adding a backend
//!
//! For a local API, implement the borrow trait on an owner or a newtype.
//! The guard must outlive the callback. A consumer can depend solely on
//! the shared native type and this crate.
//!
//! ```
//! use raw_gpu_handle::BorrowNative;
//! struct NativeBuffer { capacity: u64 }
//! struct LibraryBuffer(Option<NativeBuffer>);
//!
//! impl BorrowNative<NativeBuffer> for LibraryBuffer {
//!     unsafe fn with_native<R>(&self, f: impl FnOnce(&NativeBuffer) -> R) -> Option<R> {
//!         self.0.as_ref().map(f)
//!     }
//! }
//!
//! fn capacity(b: &impl BorrowNative<NativeBuffer>) -> Option<u64> {
//!     // Only inspect immutable metadata. No reference escapes.
//!     unsafe { b.with_native(|native| native.capacity) }
//! }
//! assert_eq!(capacity(&LibraryBuffer(Some(NativeBuffer { capacity: 64 }))), Some(64));
//! assert_eq!(capacity(&LibraryBuffer(None)), None);
//! ```
//!
//! For external sharing, use [`Export`] and [`Import`] with the same descriptor
//! and owned handle on both sides. A transfer is consumed even when import
//! fails. Never infer the validity of a native resource from its metadata.
//!
//! ```compile_fail
//! use raw_gpu_handle::External;
//! fn duplicate<D, H>(resource: External<D,H>) {
//!     drop(resource);
//!     drop(resource); // An owned transfer cannot be consumed twice.
//! }
//! ```
#![deny(unsafe_op_in_unsafe_fn)]

use std::num::NonZeroU64;

/// Stable identifiers from the originating API, never device enumeration indices.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceId {
    pub device_uuid: [u8; 16],
    pub driver_uuid: [u8; 16],
}

/// Owned transport plus reconstruction metadata. Use an owned OS handle, never
/// an integer copied from another process. Metadata alone conveys no authority.
#[derive(Debug)]
pub struct External<D, H> {
    pub descriptor: D,
    pub handle: H,
}

/// Distinguish Vulkan opaque FDs from dma-bufs and sync files at compile time.
#[cfg(unix)]
#[derive(Debug)]
pub struct OpaqueFd(pub std::os::fd::OwnedFd);

/// Owned NT handle for Vulkan OPAQUE_WIN32, never a KMT handle.
#[cfg(windows)]
#[derive(Debug)]
pub struct OpaqueWin32(pub std::os::windows::io::OwnedHandle);

/// Vulkan external resource profiles, usable without linking ash.
#[cfg(any(unix, windows))]
pub mod vulkan {
    #[cfg(unix)]
    pub use super::OpaqueFd as Opaque;
    #[cfg(windows)]
    pub use super::OpaqueWin32 as Opaque;
    use super::{Buffer, DeviceId, External};
    /// Dedicated opaque allocation. Buffer usage depends on the transfer type.
    /// The whole logical buffer must be initialized and idle before transfer.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct Dedicated {
        pub id: DeviceId,
        pub allocation_size: u64,
        pub memory_type: u32,
    }
    /// Dedicated exclusive STORAGE_BUFFER | TRANSFER_SRC | TRANSFER_DST.
    /// Release to EXTERNAL after initialization and acquire on the receiver.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct Storage(pub Buffer<Dedicated>);
    pub type StorageTransfer = External<Storage, Opaque>;
    /// Host-initialized exclusive TRANSFER_SRC, with no producer queue use.
    pub type Transfer = External<Buffer<Dedicated>, Opaque>;
    /// Single-level, single-layer, single-sample optimal RGBA8_UNORM 2D
    /// image with exclusive TRANSFER_SRC | TRANSFER_DST usage. Release to
    /// EXTERNAL in GENERAL before export, acquire from EXTERNAL after import.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Rgba8Image {
        /// Both endpoints must include SAMPLED in image creation iff true.
        pub sampled: bool,
        pub memory: Dedicated,
        pub width: u32,
        pub height: u32,
    }
    pub type ImageTransfer = External<Rgba8Image, Opaque>;
    /// Opaque binary or timeline semaphore with origin identity.
    pub type SemaphoreTransfer = External<(DeviceId, super::Semaphore), Opaque>;
}

/// A byte range inside an allocation. Use [`Region::new`] before binding memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    offset: u64,
    length: NonZeroU64,
}

impl Region {
    pub fn new(offset: u64, length: u64, allocation_size: u64, alignment: u64) -> Option<Self> {
        if alignment == 0
            || !offset.is_multiple_of(alignment)
            || offset.checked_add(length)? > allocation_size
        {
            return None;
        }
        Some(Self {
            offset,
            length: NonZeroU64::new(length)?,
        })
    }
    pub fn offset(self) -> u64 {
        self.offset
    }
    pub fn length(self) -> u64 {
        self.length.get()
    }
}

/// Allocation details are profile-specific (e.g. Vulkan memory type or DRM modifier).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Buffer<M> {
    pub memory: M,
    pub region: Region,
}

/// One plane of an explicitly laid out image. Units are bytes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Plane {
    pub region: Region,
    pub row_pitch: NonZeroU64,
}

/// F describes the agreed format and image creation parameters. L describes
/// tiling/layout, e.g. a DRM modifier and plane list, or an opaque layout.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Texture<M, F, L> {
    pub memory: M,
    pub extent: [std::num::NonZeroU32; 3],
    pub format: F,
    pub layout: L,
}

/// Synchronization payload. A timeline value names the point to wait for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Semaphore {
    Binary,
    Timeline(u64),
}

/// Consume an owner to transfer its resource. Implementations must describe
/// pending work, lifetime requirements and ownership on failure.
pub trait Export<D, H>: Sized {
    type Error;
    fn export(self) -> Result<External<D, H>, Self::Error>;
}

/// Implement on a local device or adapter wrapper for each supported profile.
pub trait Import<D, H> {
    type Resource;
    type Error;
    /// # Safety
    /// The handle must be live, authentic and match all metadata. The caller
    /// must satisfy the profile's device, synchronization, initialization,
    /// aliasing and lifetime rules, including across processes.
    unsafe fn import(&self, external: External<D, H>) -> Result<Self::Resource, Self::Error>;
}

/// Scoped native access for objects such as devices, queues and textures.
/// The callback must obey the owning API's synchronization rules. Implementors
/// must keep the native handle alive throughout the callback.
pub trait BorrowNative<T: ?Sized> {
    /// # Safety
    /// Do not destroy, retain or use the object outside the callback. Complete
    /// submitted work and restore any state tracked by the owner before return.
    unsafe fn with_native<R>(&self, f: impl FnOnce(&T) -> R) -> Option<R>;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_bindings() {
        for (off, len, size, align) in [
            (0, 0, 8, 1),
            (3, 2, 8, 2),
            (0, 1, 1, 0),
            (4, 5, 8, 4),
            (u64::MAX, 1, u64::MAX, 1),
        ] {
            assert_eq!(Region::new(off, len, size, align), None);
        }
    }
    #[test]
    fn exact_end_is_valid() {
        let r = Region::new(8, 4, 12, 4).unwrap();
        assert_eq!((r.offset(), r.length()), (8, 4));
    }
}
