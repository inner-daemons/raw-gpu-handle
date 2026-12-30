//! Single-datagram Linux buffer transfers between trusted peers.
//! The wire format is RGH1, device and driver UUIDs, then little-endian
//! allocation size (u64), memory type (u32) and buffer length (u64).
use crate::{Dedicated, Transfer};
use raw_gpu_handle::{Buffer, DeviceId, External, OpaqueFd, Region};
use rustix::net::*;
use std::{
    io::{self, IoSlice, IoSliceMut},
    mem::MaybeUninit,
    os::{fd::AsFd, unix::net::UnixDatagram},
};

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid RGH1 buffer transfer")
}

/// Consume the transfer even on send failure. Use a connected socket pair.
pub fn send(socket: &UnixDatagram, transfer: Transfer) -> io::Result<()> {
    let d = transfer.descriptor;
    if d.region.offset() != 0 {
        return Err(invalid());
    }
    let mut bytes = Vec::with_capacity(56);
    bytes.extend(b"RGH1");
    bytes.extend(d.memory.id.device_uuid);
    bytes.extend(d.memory.id.driver_uuid);
    bytes.extend(d.memory.allocation_size.to_le_bytes());
    bytes.extend(d.memory.memory_type.to_le_bytes());
    bytes.extend(d.region.length().to_le_bytes());
    let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(1))];
    let mut control = SendAncillaryBuffer::new(&mut space);
    let rights = [transfer.handle.0.as_fd()];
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
        || &bytes[..4] != b"RGH1"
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
    let allocation_size = u64::from_le_bytes(bytes[36..44].try_into().unwrap());
    let memory_type = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
    let len = u64::from_le_bytes(bytes[48..].try_into().unwrap());
    if memory_type >= 32 || !len.is_multiple_of(4) {
        return Err(invalid());
    }
    let region = Region::new(0, len, allocation_size, 1).ok_or_else(invalid)?;
    let memory = Dedicated {
        id,
        allocation_size,
        memory_type,
    };
    Ok(External {
        descriptor: Buffer { memory, region },
        handle,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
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
