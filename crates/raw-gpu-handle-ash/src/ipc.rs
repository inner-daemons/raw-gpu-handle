//! Single-datagram Linux GPU transfers between trusted peers.
//! The wire format is RGH1, device and driver UUIDs, then little-endian
//! allocation size (u64), memory type (u32) and buffer length (u64).
//! RGI1 replaces length with width and height (u32 each). RGI2 adds SAMPLED usage. RGS1 uses
//! the UUIDs followed by a kind byte (0 binary, 1 timeline), 11 reserved zero bytes
//! and a little-endian u64 wait value. Binary wait values must be zero.
use crate::{Dedicated, Transfer};
use raw_gpu_handle::{Buffer, DeviceId, External, OpaqueFd, Region};
use raw_gpu_handle::{
    Semaphore,
    vulkan::{ImageTransfer, Rgba8Image, SemaphoreTransfer},
};
use rustix::net::*;
use std::{
    io::{self, IoSlice, IoSliceMut},
    mem::MaybeUninit,
    os::{fd::AsFd, unix::net::UnixDatagram},
};

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid GPU handle datagram")
}

/// Consume the transfer even on send failure. Use a connected socket pair.
pub fn send(socket: &UnixDatagram, transfer: Transfer) -> io::Result<()> {
    let d = transfer.descriptor;
    if d.region.offset() != 0 {
        return Err(invalid());
    }
    let mut bytes = memory_header(b"RGH1", d.memory)?;
    bytes[48..].copy_from_slice(&d.region.length().to_le_bytes());
    if !d.region.length().is_multiple_of(4) || d.region.length() > d.memory.allocation_size {
        return Err(invalid());
    }
    send_frame(socket, bytes, transfer.handle)
}

fn header(tag: &[u8; 4], id: DeviceId) -> [u8; 56] {
    let mut bytes = [0; 56];
    bytes[..4].copy_from_slice(tag);
    bytes[4..20].copy_from_slice(&id.device_uuid);
    bytes[20..36].copy_from_slice(&id.driver_uuid);
    bytes
}

fn memory_header(tag: &[u8; 4], memory: Dedicated) -> io::Result<[u8; 56]> {
    if memory.allocation_size == 0 || memory.memory_type >= 32 {
        return Err(invalid());
    }
    let mut bytes = header(tag, memory.id);
    bytes[36..44].copy_from_slice(&memory.allocation_size.to_le_bytes());
    bytes[44..48].copy_from_slice(&memory.memory_type.to_le_bytes());
    Ok(bytes)
}

fn send_frame(socket: &UnixDatagram, bytes: [u8; 56], handle: OpaqueFd) -> io::Result<()> {
    let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(1))];
    let mut control = SendAncillaryBuffer::new(&mut space);
    let rights = [handle.0.as_fd()];
    if !control.push(SendAncillaryMessage::ScmRights(&rights)) {
        return Err(invalid());
    }
    let n = sendmsg(
        socket,
        &[IoSlice::new(&bytes)],
        &mut control,
        SendFlags::NOSIGNAL,
    )?;
    if n != bytes.len() {
        return Err(invalid());
    }
    Ok(())
}

/// Reject truncated, malformed or multi-FD messages. The caller must still
/// authenticate the sender before passing the result to an unsafe importer.
pub fn receive(socket: &UnixDatagram) -> io::Result<Transfer> {
    let (bytes, id, handle) = receive_frame(socket, b"RGH1")?;
    let memory = decode_memory(&bytes, id)?;
    let len = u64::from_le_bytes(bytes[48..].try_into().unwrap());
    if !len.is_multiple_of(4) {
        return Err(invalid());
    }
    let region = Region::new(0, len, memory.allocation_size, 1).ok_or_else(invalid)?;
    Ok(External {
        descriptor: Buffer { memory, region },
        handle,
    })
}

fn receive_frame(
    socket: &UnixDatagram,
    tag: &[u8; 4],
) -> io::Result<([u8; 56], DeviceId, OpaqueFd)> {
    let mut bytes = [0; 56];
    let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(2))];
    let mut control = RecvAncillaryBuffer::new(&mut space);
    let msg = recvmsg(
        socket,
        &mut [IoSliceMut::new(&mut bytes)],
        &mut control,
        RecvFlags::CMSG_CLOEXEC,
    )?;
    if msg.bytes != 56
        || msg
            .flags
            .intersects(ReturnFlags::TRUNC | ReturnFlags::CTRUNC)
        || (&bytes[..4] != tag && !(tag == b"RGI1" && &bytes[..4] == b"RGI2"))
    {
        return Err(invalid());
    }
    let mut messages = control.drain();
    let Some(RecvAncillaryMessage::ScmRights(mut fds)) = messages.next() else {
        return Err(invalid());
    };
    let handle = OpaqueFd(fds.next().ok_or_else(invalid)?);
    if fds.next().is_some() || messages.next().is_some() {
        return Err(invalid());
    }
    let id = DeviceId {
        device_uuid: bytes[4..20].try_into().unwrap(),
        driver_uuid: bytes[20..36].try_into().unwrap(),
    };
    Ok((bytes, id, handle))
}

fn decode_memory(bytes: &[u8; 56], id: DeviceId) -> io::Result<Dedicated> {
    let allocation_size = u64::from_le_bytes(bytes[36..44].try_into().unwrap());
    let memory_type = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
    if allocation_size == 0 || memory_type >= 32 {
        return Err(invalid());
    }
    Ok(Dedicated {
        id,
        allocation_size,
        memory_type,
    })
}

/// Send a fully released RGBA8 image to a trusted peer.
pub fn send_image(socket: &UnixDatagram, transfer: ImageTransfer) -> io::Result<()> {
    let d = transfer.descriptor;
    if d.width == 0 || d.height == 0 {
        return Err(invalid());
    }
    let mut bytes = memory_header(if d.sampled { b"RGI2" } else { b"RGI1" }, d.memory)?;
    bytes[48..52].copy_from_slice(&d.width.to_le_bytes());
    bytes[52..].copy_from_slice(&d.height.to_le_bytes());
    send_frame(socket, bytes, transfer.handle)
}

/// Decode an image transfer. Authenticate the sender before import.
pub fn receive_image(socket: &UnixDatagram) -> io::Result<ImageTransfer> {
    let (bytes, id, handle) = receive_frame(socket, b"RGI1")?;
    let memory = decode_memory(&bytes, id)?;
    let width = u32::from_le_bytes(bytes[48..52].try_into().unwrap());
    let height = u32::from_le_bytes(bytes[52..].try_into().unwrap());
    if width == 0 || height == 0 {
        return Err(invalid());
    }
    Ok(External {
        descriptor: Rgba8Image {
            sampled: &bytes[..4] == b"RGI2",
            memory,
            width,
            height,
        },
        handle,
    })
}

/// Send an opaque semaphore reference, without signaling it.
pub fn send_semaphore(socket: &UnixDatagram, transfer: SemaphoreTransfer) -> io::Result<()> {
    let (id, kind) = transfer.descriptor;
    let mut bytes = header(b"RGS1", id);
    if let Semaphore::Timeline(value) = kind {
        bytes[36] = 1;
        bytes[48..].copy_from_slice(&value.to_le_bytes());
    }
    send_frame(socket, bytes, transfer.handle)
}

/// Decode a semaphore reference. Authenticate the sender before import.
pub fn receive_semaphore(socket: &UnixDatagram) -> io::Result<SemaphoreTransfer> {
    let (bytes, id, handle) = receive_frame(socket, b"RGS1")?;
    if bytes[37..48] != [0; 11] {
        return Err(invalid());
    }
    let value = u64::from_le_bytes(bytes[48..].try_into().unwrap());
    let kind = match bytes[36] {
        0 if value == 0 => Semaphore::Binary,
        1 => Semaphore::Timeline(value),
        _ => return Err(invalid()),
    };
    Ok(External {
        descriptor: (id, kind),
        handle,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn semaphore_frames_preserve_kind_and_reject_type_confusion() {
        let (a, b) = UnixDatagram::pair().unwrap();
        let id = DeviceId {
            device_uuid: [2; 16],
            driver_uuid: [3; 16],
        };
        // Only exercise the transport. These stand-ins never reach Vulkan.
        for kind in [
            Semaphore::Binary,
            Semaphore::Timeline(0),
            Semaphore::Timeline(u64::MAX),
        ] {
            let make = || External {
                descriptor: (id, kind),
                handle: OpaqueFd(std::fs::File::open("/dev/null").unwrap().into()),
            };
            send_semaphore(&a, make()).unwrap();
            assert_eq!(receive_semaphore(&b).unwrap().descriptor, (id, kind));
            send_semaphore(&a, make()).unwrap();
            assert_eq!(
                receive_image(&b).unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
        }
    }

    #[test]
    fn rejects_missing_rights_and_bad_frames() {
        let (a, b) = UnixDatagram::pair().unwrap();
        for n in [4, 56, 57] {
            let mut data = vec![0; n];
            data[..4].copy_from_slice(b"RGH1");
            a.send(&data).unwrap();
            assert_eq!(receive(&b).unwrap_err().kind(), io::ErrorKind::InvalidData);
        }
    }
}
