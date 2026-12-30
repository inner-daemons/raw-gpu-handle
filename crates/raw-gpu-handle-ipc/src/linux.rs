use super::*;
use raw_gpu_handle::{
    External, OpaqueFd,
    vulkan::{ImageTransfer, SemaphoreTransfer, Transfer},
};
use rustix::net::*;
use std::{
    io::{self, IoSlice, IoSliceMut},
    mem::MaybeUninit,
    os::{fd::AsFd, unix::net::UnixDatagram},
};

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

fn receive_frame(socket: &UnixDatagram) -> io::Result<([u8; 56], OpaqueFd)> {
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
    Ok((bytes, handle))
}

pub fn send_typed<D: Wire>(
    socket: &UnixDatagram,
    transfer: External<D, OpaqueFd>,
) -> io::Result<()> {
    send_frame(socket, transfer.descriptor.encode()?, transfer.handle)
}
pub fn receive_typed<D: Wire>(socket: &UnixDatagram) -> io::Result<External<D, OpaqueFd>> {
    let (frame, handle) = receive_frame(socket)?;
    Ok(External {
        descriptor: D::decode(&frame)?,
        handle,
    })
}
/// Send one Transfer to a connected trusted peer. Consumes the handle even on error.
pub fn send(socket: &UnixDatagram, transfer: Transfer) -> io::Result<()> {
    send_typed(socket, transfer)
}
/// Receive one Transfer. Authenticate the sender before import.
pub fn receive(socket: &UnixDatagram) -> io::Result<Transfer> {
    receive_typed(socket)
}
/// Send one ImageTransfer to a connected trusted peer. Consumes the handle even on error.
pub fn send_image(socket: &UnixDatagram, transfer: ImageTransfer) -> io::Result<()> {
    send_typed(socket, transfer)
}
/// Receive one ImageTransfer. Authenticate the sender before import.
pub fn receive_image(socket: &UnixDatagram) -> io::Result<ImageTransfer> {
    receive_typed(socket)
}
/// Send one SemaphoreTransfer to a connected trusted peer. Consumes the handle even on error.
pub fn send_semaphore(socket: &UnixDatagram, transfer: SemaphoreTransfer) -> io::Result<()> {
    send_typed(socket, transfer)
}
/// Receive one SemaphoreTransfer. Authenticate the sender before import.
pub fn receive_semaphore(socket: &UnixDatagram) -> io::Result<SemaphoreTransfer> {
    receive_typed(socket)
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
