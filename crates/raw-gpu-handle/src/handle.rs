//! Platform-specific raw OS and GPU API handle primitives.
//!
//! # Handle Ownership Semantics
//!
//! Raw handle types in this module are non-owning `Copy` descriptors, similar
//! to `raw-window-handle`. Different operating systems and graphics APIs have
//! different handle-transfer rules that consumers MUST respect:
//!
//! - **POSIX file descriptors (`OpaqueFd`, `DmaBufFd`, `SyncFd`)**:
//!   In Vulkan, importing a file descriptor via `vkAllocateMemory`
//!   (`VkImportMemoryFdInfoKHR`) or `vkImportSemaphoreFdKHR` **transfers
//!   ownership** of the descriptor to the Vulkan driver on success (the driver
//!   will close it when the object is destroyed or earlier). If the caller
//!   wishes to keep the original descriptor or import it into multiple devices,
//!   it MUST duplicate it first (e.g., via `fcntl(fd, F_DUPFD_CLOEXEC, 0)`).
//!   On import failure, ownership is *not* transferred and the caller remains
//!   responsible for closing it.
//! - **Windows NT handles (`Win32OpaqueNt`, `D3D12ResourceNt`, `D3D12HeapNt`,
//!   `D3D12FenceNt`, `D3D11TextureNt`)**:
//!   Importing a Win32 NT `HANDLE` into Vulkan, Direct3D 12, or CUDA does
//!   **not** transfer ownership. The importing API acquires its own kernel
//!   reference, and the exporter remains responsible for closing the handle
//!   with `CloseHandle` once no longer needed.
//! - **Apple Metal / IOSurface handles**:
//!   Pointers are non-owning references whose backing Objective-C /
//!   CoreFoundation object must remain retained while imported.

use core::ffi::{c_int, c_void};

/// A raw POSIX file descriptor (`int`) on Unix-like platforms.
///
/// The wrapped integer is expected to be a valid, non-negative file descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct RawFdHandle(c_int);

impl RawFdHandle {
    /// Creates a new [`RawFdHandle`] from a raw file descriptor.
    ///
    /// Returns `None` if `fd < 0`.
    #[inline]
    pub const fn new(fd: c_int) -> Option<Self> {
        if fd < 0 { None } else { Some(Self(fd)) }
    }

    /// Creates a [`RawFdHandle`] without checking for negativity.
    ///
    /// # Safety
    /// `fd` must be a valid open file descriptor (`>= 0`).
    #[inline]
    pub const unsafe fn new_unchecked(fd: c_int) -> Self {
        Self(fd)
    }

    /// Returns the underlying POSIX file descriptor integer.
    #[inline]
    pub const fn as_raw_fd(self) -> c_int {
        self.0
    }
}

/// A raw Windows kernel `HANDLE` (`*mut c_void` / `isize`).
///
/// Stored as `isize` so it implements `Send + Sync + Copy` in `#![no_std]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Win32Handle(isize);

impl Win32Handle {
    /// Creates a new [`Win32Handle`] from a raw `isize`.
    ///
    /// Returns `None` for null (`0`) or `INVALID_HANDLE_VALUE` (`-1`).
    #[inline]
    pub const fn new(handle: isize) -> Option<Self> {
        if handle == 0 || handle == -1 {
            None
        } else {
            Some(Self(handle))
        }
    }

    /// Creates a new [`Win32Handle`] from a raw pointer.
    ///
    /// Returns `None` for null or `INVALID_HANDLE_VALUE` (`-1 as *mut c_void`).
    #[inline]
    pub fn from_ptr(ptr: *mut c_void) -> Option<Self> {
        Self::new(ptr as isize)
    }

    /// Returns the handle as a raw `isize`.
    #[inline]
    pub const fn as_raw(self) -> isize {
        self.0
    }

    /// Returns the handle as a raw `*mut c_void` pointer.
    #[inline]
    pub const fn as_ptr(self) -> *mut c_void {
        self.0 as *mut c_void
    }
}

/// A non-owning pointer to an Apple Metal object (`id<MTLTexture>`,
/// `id<MTLBuffer>`, `id<MTLSharedEvent>`, or `IOSurfaceRef`).
///
/// Stored as `usize` so it is `Send + Sync + Copy` in `#![no_std]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct MetalObjectHandle(usize);

impl MetalObjectHandle {
    /// Creates a new [`MetalObjectHandle`] from a non-null pointer.
    #[inline]
    pub fn from_ptr(ptr: *mut c_void) -> Option<Self> {
        if ptr.is_null() {
            None
        } else {
            Some(Self(ptr as usize))
        }
    }

    /// Returns the underlying pointer as `*mut c_void`.
    #[inline]
    pub const fn as_ptr(self) -> *mut c_void {
        self.0 as *mut c_void
    }
}

/// Classification of an external memory handle kind, independent of an actual
/// handle value. Useful for capability queries and export requests.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryHandleKind {
    /// POSIX opaque file descriptor (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`,
    /// CUDA `CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD`).
    OpaqueFd,
    /// Linux DMA-BUF file descriptor (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT`).
    DmaBufFd,
    /// Windows NT opaque handle (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT`,
    /// CUDA `CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32`).
    Win32OpaqueNt,
    /// Legacy Windows KMT global handle (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT`).
    Win32OpaqueKmt,
    /// Direct3D 12 shared committed resource NT handle
    /// (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT`,
    /// `ID3D12Device::CreateSharedHandle` on `ID3D12Resource`).
    D3D12ResourceNt,
    /// Direct3D 12 shared heap NT handle
    /// (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP_BIT`,
    /// `ID3D12Device::CreateSharedHandle` on `ID3D12Heap`).
    D3D12HeapNt,
    /// Direct3D 11 / DXGI shared texture NT handle
    /// (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT`).
    D3D11TextureNt,
    /// Apple `IOSurface` (`IOSurfaceRef` pointer or global ID).
    IoSurface,
    /// Apple Metal `MTLTexture` pointer (`VK_EXT_metal_objects`).
    MetalTexture,
    /// Apple Metal `MTLBuffer` pointer (`VK_EXT_metal_objects`).
    MetalBuffer,
}

/// A non-owning platform handle referencing shareable GPU memory or a GPU
/// resource allocation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RawMemoryHandle {
    /// POSIX opaque memory file descriptor (`OPAQUE_FD`).
    OpaqueFd(RawFdHandle),
    /// Linux DMA-BUF file descriptor (`DMA_BUF_EXT`).
    DmaBufFd(RawFdHandle),
    /// Windows NT opaque memory handle (`OPAQUE_WIN32`).
    Win32OpaqueNt(Win32Handle),
    /// Legacy Windows KMT handle (`OPAQUE_WIN32_KMT`).
    Win32OpaqueKmt(Win32Handle),
    /// Direct3D 12 shared `ID3D12Resource` NT handle (`D3D12_RESOURCE`).
    D3D12ResourceNt(Win32Handle),
    /// Direct3D 12 shared `ID3D12Heap` NT handle (`D3D12_HEAP`).
    D3D12HeapNt(Win32Handle),
    /// Direct3D 11 / DXGI shared texture NT handle (`D3D11_TEXTURE`).
    D3D11TextureNt(Win32Handle),
    /// Apple `IOSurfaceRef` pointer.
    IoSurface(MetalObjectHandle),
    /// Apple `id<MTLTexture>` pointer (`VK_EXT_metal_objects`).
    MetalTexture(MetalObjectHandle),
    /// Apple `id<MTLBuffer>` pointer (`VK_EXT_metal_objects`).
    MetalBuffer(MetalObjectHandle),
}

impl RawMemoryHandle {
    /// Returns the [`MemoryHandleKind`] corresponding to this handle variant.
    #[inline]
    pub const fn kind(&self) -> MemoryHandleKind {
        match self {
            Self::OpaqueFd(_) => MemoryHandleKind::OpaqueFd,
            Self::DmaBufFd(_) => MemoryHandleKind::DmaBufFd,
            Self::Win32OpaqueNt(_) => MemoryHandleKind::Win32OpaqueNt,
            Self::Win32OpaqueKmt(_) => MemoryHandleKind::Win32OpaqueKmt,
            Self::D3D12ResourceNt(_) => MemoryHandleKind::D3D12ResourceNt,
            Self::D3D12HeapNt(_) => MemoryHandleKind::D3D12HeapNt,
            Self::D3D11TextureNt(_) => MemoryHandleKind::D3D11TextureNt,
            Self::IoSurface(_) => MemoryHandleKind::IoSurface,
            Self::MetalTexture(_) => MemoryHandleKind::MetalTexture,
            Self::MetalBuffer(_) => MemoryHandleKind::MetalBuffer,
        }
    }

    /// Returns `true` if this handle is driver-opaque and therefore requires
    /// matching `driver_uuid` in addition to `device_uuid` / `luid`.
    #[inline]
    pub const fn is_driver_opaque(&self) -> bool {
        matches!(
            self,
            Self::OpaqueFd(_) | Self::Win32OpaqueNt(_) | Self::Win32OpaqueKmt(_)
        )
    }

    /// Returns `true` if importing this handle into Vulkan transfers POSIX FD
    /// ownership on success.
    #[inline]
    pub const fn transfers_fd_ownership_on_vulkan_import(&self) -> bool {
        matches!(self, Self::OpaqueFd(_) | Self::DmaBufFd(_))
    }
}

/// Classification of an external synchronization primitive handle kind.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SyncHandleKind {
    /// POSIX opaque semaphore FD (`VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT`).
    /// Supports both timeline and binary semaphores.
    OpaqueFd,
    /// Linux `sync_file` FD (`VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT`).
    /// Binary-only with temporary transference semantics (commonly used with DMA-BUF / KMS).
    SyncFd,
    /// Windows NT opaque semaphore handle (`VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT`).
    Win32OpaqueNt,
    /// Direct3D 12 shared `ID3D12Fence` NT handle
    /// (`VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT`).
    /// Maps directly to Vulkan timeline semaphores and CUDA `D3D12_FENCE`.
    D3D12FenceNt,
    /// Apple `id<MTLSharedEvent>` pointer (`VK_EXT_metal_objects`).
    MetalSharedEvent,
}

/// A non-owning platform handle referencing a shareable GPU synchronization
/// primitive (timeline semaphore, D3D12 fence, Metal shared event, or Linux
/// `sync_file`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RawSyncHandle {
    /// POSIX opaque semaphore file descriptor (`OPAQUE_FD`).
    OpaqueFd(RawFdHandle),
    /// Linux `sync_file` binary fence/semaphore file descriptor (`SYNC_FD`).
    SyncFd(RawFdHandle),
    /// Windows NT opaque semaphore handle (`OPAQUE_WIN32`).
    Win32OpaqueNt(Win32Handle),
    /// Direct3D 12 shared `ID3D12Fence` NT handle (`D3D12_FENCE`).
    D3D12FenceNt(Win32Handle),
    /// Apple `id<MTLSharedEvent>` pointer.
    MetalSharedEvent(MetalObjectHandle),
}

impl RawSyncHandle {
    /// Returns the [`SyncHandleKind`] corresponding to this handle variant.
    #[inline]
    pub const fn kind(&self) -> SyncHandleKind {
        match self {
            Self::OpaqueFd(_) => SyncHandleKind::OpaqueFd,
            Self::SyncFd(_) => SyncHandleKind::SyncFd,
            Self::Win32OpaqueNt(_) => SyncHandleKind::Win32OpaqueNt,
            Self::D3D12FenceNt(_) => SyncHandleKind::D3D12FenceNt,
            Self::MetalSharedEvent(_) => SyncHandleKind::MetalSharedEvent,
        }
    }
}

#[cfg(all(feature = "std", unix))]
impl From<std::os::fd::BorrowedFd<'_>> for RawFdHandle {
    #[inline]
    fn from(fd: std::os::fd::BorrowedFd<'_>) -> Self {
        use std::os::fd::AsRawFd;
        // Safety: BorrowedFd guarantees a valid, open non-negative file descriptor.
        unsafe { Self::new_unchecked(fd.as_raw_fd()) }
    }
}

#[cfg(all(feature = "std", windows))]
impl TryFrom<std::os::windows::io::BorrowedHandle<'_>> for Win32Handle {
    type Error = ();

    #[inline]
    fn try_from(handle: std::os::windows::io::BorrowedHandle<'_>) -> Result<Self, Self::Error> {
        use std::os::windows::io::AsRawHandle;
        Self::from_ptr(handle.as_raw_handle()).ok_or(())
    }
}
