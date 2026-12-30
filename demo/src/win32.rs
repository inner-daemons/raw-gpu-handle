//! A private child pipe binds each offer to its producer. Only the parent
//! duplicates handles. The child never accepts a handle number from stdin.
use raw_gpu_handle::vulkan::Transfer;
use raw_gpu_handle_ipc::win32;
use std::{
    io::{self, Read, Write},
    os::windows::io::AsHandle,
    process::{Command, Stdio},
};

pub fn send(transfer: Transfer) -> io::Result<()> {
    let mut out = io::stdout().lock();
    out.write_all(&win32::offer(&transfer)?)?;
    out.flush()?;
    let mut ack = [0; 1];
    io::stdin().read_exact(&mut ack)?;
    if ack != [1] {
        return Err(io::Error::other("invalid handle acknowledgment"));
    }
    drop(transfer);
    Ok(())
}

pub fn collect(count: usize) -> io::Result<std::vec::IntoIter<Transfer>> {
    let mut child = Command::new(std::env::current_exe()?)
        .arg("--producer")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut rx = child.stdout.take().unwrap();
    let mut tx = child.stdin.take().unwrap();
    let result = (|| {
        let mut transfers = Vec::with_capacity(count);
        for _ in 0..count {
            let mut bytes = [0; 64];
            rx.read_exact(&mut bytes)?;
            // The producer is our own child. It retains each source handle
            // until the successful duplication is acknowledged below.
            transfers.push(unsafe { win32::receive(child.as_handle(), &bytes)? });
            tx.write_all(&[1])?;
        }
        Ok::<_, io::Error>(transfers.into_iter())
    })();
    drop(tx);
    drop(rx);
    let status = child.wait()?;
    let transfers = result?;
    if !status.success() {
        return Err(io::Error::other("GPU producer failed"));
    }
    Ok(transfers)
}
