//! Duplicate a live NT handle from a trusted process. Applications transport
//! the offer over an authenticated channel and acknowledge duplication before
//! the sender releases the original. Never interpret a peer's number locally.
use crate::{Wire, invalid};
use raw_gpu_handle::{External, OpaqueWin32};
use std::{
    io,
    os::windows::io::{AsRawHandle, BorrowedHandle, FromRawHandle, OwnedHandle},
};
use windows_sys::Win32::{
    Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle},
    System::Threading::GetCurrentProcess,
};

/// Metadata followed by a little-endian u64 source handle value.
/// Keep the original open and unused until duplication is acknowledged.
pub fn offer<D: Wire>(transfer: &External<D, OpaqueWin32>) -> io::Result<[u8; 64]> {
    let mut bytes = [0; 64];
    bytes[..56].copy_from_slice(&transfer.descriptor.encode()?);
    bytes[56..].copy_from_slice(&(transfer.handle.0.as_raw_handle() as usize as u64).to_le_bytes());
    Ok(bytes)
}

/// Duplicate a non-inheritable NT handle using an existing process handle
/// with PROCESS_DUP_HANDLE. The caller must acknowledge success to the sender.
///
/// # Safety
/// The offer must be authentic, fresh and from the given trusted process,
/// which must keep the original GPU handle live throughout this call. Do not
/// accept arbitrary handle numbers, pseudo-handles or KMT resources.
pub unsafe fn receive<D: Wire>(
    source: BorrowedHandle<'_>,
    bytes: &[u8; 64],
) -> io::Result<External<D, OpaqueWin32>> {
    let descriptor = D::decode(bytes[..56].try_into().unwrap())?;
    let value = u64::from_le_bytes(bytes[56..].try_into().unwrap());
    let value = usize::try_from(value).map_err(|_| invalid())?;
    if value == 0 || value > isize::MAX as usize {
        return Err(invalid());
    }
    let mut local = std::ptr::null_mut();
    unsafe {
        if DuplicateHandle(
            source.as_raw_handle(),
            value as _,
            GetCurrentProcess(),
            &mut local,
            0,
            0,
            DUPLICATE_SAME_ACCESS,
        ) == 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(External {
            descriptor,
            handle: OpaqueWin32(OwnedHandle::from_raw_handle(local)),
        })
    }
}
