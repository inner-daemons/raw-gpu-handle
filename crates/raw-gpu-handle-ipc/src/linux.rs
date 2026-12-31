use super::*;
use raw_gpu_handle::{
    External, OpaqueFd,
    vulkan::{ImageTransfer, SemaphoreTransfer, Transfer},
};
use rustix::net::*;
use std::{
    io::{self, IoSlice, IoSliceMut},
    mem::MaybeUninit,
    os::{
        fd::{AsFd, BorrowedFd},
        unix::net::UnixDatagram,
    },
};

fn send_frame(socket: &UnixDatagram, bytes: &[u8], rights: &[BorrowedFd<'_>]) -> io::Result<()> {
    let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(2))];
    let mut control = SendAncillaryBuffer::new(&mut space);
    if !control.push(SendAncillaryMessage::ScmRights(rights)) {
        return Err(invalid());
    }
    let n = sendmsg(
        socket,
        &[IoSlice::new(bytes)],
        &mut control,
        SendFlags::NOSIGNAL,
    )?;
    if n != bytes.len() {
        return Err(invalid());
    }
    Ok(())
}

fn receive_frame<const N: usize>(
    socket: &UnixDatagram,
    bytes: &mut [u8],
) -> io::Result<[OpaqueFd; N]> {
    let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(2))];
    let mut control = RecvAncillaryBuffer::new(&mut space);
    let msg = recvmsg(
        socket,
        &mut [IoSliceMut::new(bytes)],
        &mut control,
        RecvFlags::CMSG_CLOEXEC,
    )?;
    if msg.bytes != bytes.len()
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
    let handles = fds.by_ref().map(OpaqueFd).collect::<Vec<_>>();
    if messages.next().is_some() {
        return Err(invalid());
    }
    handles.try_into().map_err(|_| invalid())
}

/// Send one owned handle with its typed metadata. Consumes it even on failure.
pub fn send_typed<D: Wire>(
    socket: &UnixDatagram,
    transfer: External<D, OpaqueFd>,
) -> io::Result<()> {
    send_frame(
        socket,
        &transfer.descriptor.encode()?,
        &[transfer.handle.0.as_fd()],
    )
}
/// Decode a single handle. The sender must be trusted before import.
pub fn receive_typed<D: Wire>(socket: &UnixDatagram) -> io::Result<External<D, OpaqueFd>> {
    let mut frame = [0; 56];
    let [handle] = receive_frame(socket, &mut frame)?;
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

/// A resource and a semaphore transmitted in a single datagram. The producer
/// must still obey the memory profile's synchronization and ownership rules.
pub type Handoff<D> = (External<D, OpaqueFd>, SemaphoreTransfer);

/// Send metadata and descriptors in resource-then-semaphore order. Both
/// handles are consumed, even if encoding or sending fails.
pub fn send_with_semaphore<D: Wire>(
    socket: &UnixDatagram,
    resource: External<D, OpaqueFd>,
    signal: SemaphoreTransfer,
) -> io::Result<()> {
    let mut bytes = [0; 112];
    bytes[..56].copy_from_slice(&resource.descriptor.encode()?);
    bytes[56..].copy_from_slice(&signal.descriptor.encode()?);
    send_frame(
        socket,
        &bytes,
        &[resource.handle.0.as_fd(), signal.handle.0.as_fd()],
    )
}

/// Require exactly two descriptors and two matching frame types. Check
/// provenance and device compatibility before using either resource.
pub fn receive_with_semaphore<D: Wire>(socket: &UnixDatagram) -> io::Result<Handoff<D>> {
    let mut bytes = [0; 112];
    let [handle, semaphore] = receive_frame(socket, &mut bytes)?;
    let resource = External {
        descriptor: D::decode(bytes[..56].try_into().unwrap())?,
        handle,
    };
    let signal = External {
        descriptor: <(DeviceId, Semaphore)>::decode(bytes[56..].try_into().unwrap())?,
        handle: semaphore,
    };
    Ok((resource, signal))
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
    fn rejects_partial_and_surplus_handoffs() {
        let (a, b) = UnixDatagram::pair().unwrap();
        let file = std::fs::File::open("/dev/null").unwrap();
        let rights = [file.as_fd(), file.as_fd()];
        let id = DeviceId {
            device_uuid: [1; 16],
            driver_uuid: [2; 16],
        };
        let frame = (id, Semaphore::Binary).encode().unwrap();
        let mut bytes = [0; 112];
        bytes[..56].copy_from_slice(&frame);
        bytes[56..].copy_from_slice(&frame);
        send_frame(&a, &bytes, &rights[..1]).unwrap();
        assert!(receive_with_semaphore::<(DeviceId, Semaphore)>(&b).is_err());
        send_frame(&a, &frame, &rights).unwrap();
        assert!(receive_semaphore(&b).is_err());
        send_frame(&a, &bytes, &rights).unwrap();
        assert!(receive_semaphore(&b).is_err());
        bytes[56] = 0;
        send_frame(&a, &bytes, &rights).unwrap();
        assert!(receive_with_semaphore::<(DeviceId, Semaphore)>(&b).is_err());
    }
    #[test]
    fn rejected_datagrams_close_every_received_descriptor() {
        use std::{io::Read, os::unix::net::UnixStream, time::Duration};

        let (a, b) = UnixDatagram::pair().unwrap();
        // EOF proves the kernel and receiver released every duplicate, even
        // when validation failed before the ancillary data was consumed.
        for (len, count) in [(4, 1), (57, 2), (56, 2), (56, 1), (112, 2)] {
            let (mut probe, endpoint) = UnixStream::pair().unwrap();
            probe
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let rights = [endpoint.as_fd(); 2];
            send_frame(&a, &[0; 112][..len], &rights[..count]).unwrap();
            drop(endpoint);
            if len == 112 {
                assert!(receive_with_semaphore::<(DeviceId, Semaphore)>(&b).is_err());
            } else {
                assert!(receive_semaphore(&b).is_err());
            }
            assert_eq!(probe.read(&mut [0]).unwrap(), 0);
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
