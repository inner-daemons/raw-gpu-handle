//! Safe RAII wrappers around OS handles (POSIX FDs and Win32 NT `HANDLE`s).

use crate::Error;
use raw_gpu_handle::{
    MemoryHandleKind, RawMemoryHandle, RawSyncHandle, SyncHandleKind,
};

#[cfg(unix)]
use raw_gpu_handle::RawFdHandle;
#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

#[cfg(windows)]
use raw_gpu_handle::Win32Handle;

/// Owns an exported OS handle (closing the POSIX FD or Windows `HANDLE` on drop).
#[derive(Debug)]
pub struct OwnedOsHandle {
    #[cfg(unix)]
    fd: OwnedFd,
    #[cfg(windows)]
    handle: Win32Handle,
    #[cfg(not(any(unix, windows)))]
    _unsupported: (),
}

impl OwnedOsHandle {
    /// Wraps an already-owned POSIX [`OwnedFd`].
    #[cfg(unix)]
    #[inline]
    pub fn from_owned_fd(fd: OwnedFd) -> Self {
        Self { fd }
    }

    /// Takes ownership of a raw POSIX file descriptor.
    ///
    /// # Safety
    /// `fd` must be a valid, open file descriptor exclusively owned by the caller.
    #[cfg(unix)]
    #[inline]
    pub unsafe fn from_raw_fd(fd: std::ffi::c_int) -> Result<Self, Error> {
        if fd < 0 {
            return Err(Error::InvalidHandle);
        }
        Ok(Self {
            fd: unsafe { OwnedFd::from_raw_fd(fd) },
        })
    }

    /// Returns a borrowed [`RawFdHandle`] view of this owned descriptor.
    #[cfg(unix)]
    #[inline]
    pub fn as_raw_fd_handle(&self) -> RawFdHandle {
        // Safety: OwnedFd always holds a valid non-negative fd.
        unsafe { RawFdHandle::new_unchecked(self.fd.as_raw_fd()) }
    }

    /// Borrows the underlying [`OwnedFd`].
    #[cfg(unix)]
    #[inline]
    pub fn as_owned_fd(&self) -> &OwnedFd {
        &self.fd
    }

    /// Takes ownership of a raw Windows `HANDLE` (`isize`), closing it with
    /// `CloseHandle` on drop.
    #[cfg(windows)]
    #[inline]
    pub fn from_raw_win32(handle: isize) -> Result<Self, Error> {
        let h = Win32Handle::new(handle).ok_or(Error::InvalidHandle)?;
        Ok(Self { handle: h })
    }

    /// Returns a borrowed [`Win32Handle`] view of this owned handle.
    #[cfg(windows)]
    #[inline]
    pub fn as_win32_handle(&self) -> Win32Handle {
        self.handle
    }

    /// Builds a non-owning [`RawMemoryHandle`] of the specified `kind`.
    pub fn as_memory_handle(&self, kind: MemoryHandleKind) -> Result<RawMemoryHandle, Error> {
        match kind {
            #[cfg(unix)]
            MemoryHandleKind::OpaqueFd => Ok(RawMemoryHandle::OpaqueFd(self.as_raw_fd_handle())),
            #[cfg(unix)]
            MemoryHandleKind::DmaBufFd => Ok(RawMemoryHandle::DmaBufFd(self.as_raw_fd_handle())),
            #[cfg(windows)]
            MemoryHandleKind::Win32OpaqueNt => {
                Ok(RawMemoryHandle::Win32OpaqueNt(self.as_win32_handle()))
            }
            #[cfg(windows)]
            MemoryHandleKind::Win32OpaqueKmt => {
                Ok(RawMemoryHandle::Win32OpaqueKmt(self.as_win32_handle()))
            }
            #[cfg(windows)]
            MemoryHandleKind::D3D12ResourceNt => {
                Ok(RawMemoryHandle::D3D12ResourceNt(self.as_win32_handle()))
            }
            #[cfg(windows)]
            MemoryHandleKind::D3D12HeapNt => {
                Ok(RawMemoryHandle::D3D12HeapNt(self.as_win32_handle()))
            }
            #[cfg(windows)]
            MemoryHandleKind::D3D11TextureNt => {
                Ok(RawMemoryHandle::D3D11TextureNt(self.as_win32_handle()))
            }
            other => Err(Error::UnsupportedMemoryHandleKind(other)),
        }
    }

    /// Builds a non-owning [`RawSyncHandle`] of the specified `kind`.
    pub fn as_sync_handle(&self, kind: SyncHandleKind) -> Result<RawSyncHandle, Error> {
        match kind {
            #[cfg(unix)]
            SyncHandleKind::OpaqueFd => Ok(RawSyncHandle::OpaqueFd(self.as_raw_fd_handle())),
            #[cfg(unix)]
            SyncHandleKind::SyncFd => Ok(RawSyncHandle::SyncFd(self.as_raw_fd_handle())),
            #[cfg(windows)]
            SyncHandleKind::Win32OpaqueNt => {
                Ok(RawSyncHandle::Win32OpaqueNt(self.as_win32_handle()))
            }
            #[cfg(windows)]
            SyncHandleKind::D3D12FenceNt => {
                Ok(RawSyncHandle::D3D12FenceNt(self.as_win32_handle()))
            }
            other => Err(Error::UnsupportedSyncHandleKind(other)),
        }
    }
}

#[cfg(windows)]
impl Drop for OwnedOsHandle {
    fn drop(&mut self) {
        use windows::Win32::Foundation::{CloseHandle, HANDLE};
        unsafe {
            let _ = CloseHandle(HANDLE(self.handle.as_ptr()));
        }
    }
}

/// Duplicates a borrowed POSIX file descriptor with `FD_CLOEXEC`, returning an
/// [`OwnedFd`] that can safely be transferred to Vulkan without invalidating
/// the caller's original descriptor.
#[cfg(unix)]
pub fn dup_fd(fd: RawFdHandle) -> Result<OwnedFd, Error> {
    let duped = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) };
    if duped < 0 {
        return Err(Error::Io(std::io::Error::last_os_error()));
    }
    Ok(unsafe { OwnedFd::from_raw_fd(duped) })
}
