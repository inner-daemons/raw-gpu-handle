#[cfg(windows)]
mod win32;
#[cfg(not(any(windows, target_os = "linux", target_vendor = "apple")))]
fn main() {
    eprintln!(
        "The opaque handle demo requires Linux or Windows. Run cargo test --workspace for portable checks."
    );
}

#[cfg(any(windows, target_os = "linux"))]
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    round_trip(std::env::args().nth(1).as_deref()).await
}

#[cfg(any(windows, target_os = "linux"))]
async fn round_trip(mode: Option<&str>) -> Result<(), Box<dyn std::error::Error>> {
    use raw_gpu_handle::{Export, Import};
    use raw_gpu_handle_wgpu as bridge;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
    let sizes = [4, 68, 4096];
    #[cfg(target_os = "linux")]
    use raw_gpu_handle_ipc as ipc;
    #[cfg(target_os = "linux")]
    use std::{
        os::{
            fd::{AsFd, OwnedFd},
            unix::net::UnixDatagram,
        },
        process::{Command, Stdio},
    };
    // The parent receives from a private socket pair. Only our own child
    // produces metadata, never an externally supplied socket or path.
    #[cfg(target_os = "linux")]
    let mut receiver = if mode == Some("--ipc") {
        let (rx, tx) = UnixDatagram::pair()?;
        let status = Command::new(std::env::current_exe()?)
            .arg("--producer")
            .stdin(Stdio::from(OwnedFd::from(tx)))
            .status()?;
        if !status.success() {
            return Err("GPU producer failed".into());
        }
        rx.set_nonblocking(true)?;
        let transfers = sizes
            .iter()
            .map(|_| ipc::receive(&rx))
            .collect::<Result<Vec<_>, _>>()?;
        Some(transfers.into_iter())
    } else {
        None
    };

    #[cfg(windows)]
    let mut receiver = if mode == Some("--ipc") {
        Some(win32::collect(sizes.len())?)
    } else {
        None
    };
    let (device, queue) = if let Some(rx) = &receiver {
        let first = rx.as_slice().first().ok_or("missing transfer")?;
        let source = first.descriptor.memory.id;
        if rx
            .as_slice()
            .iter()
            .any(|t| t.descriptor.memory.id != source)
        {
            return Err("multiple source devices in a single batch".into());
        }
        bridge::open(
            bridge::matching_adapter(&adapters, source)?,
            &Default::default(),
        )?
    } else {
        adapters
            .iter()
            .find_map(|adapter| bridge::open(adapter, &Default::default()).ok())
            .ok_or("no Vulkan adapter with opaque handle support")?
    };
    let bridge = bridge::Device(&device);
    for size in sizes {
        let bytes: Vec<u8> = (0..size).map(|i| (i * 37 + 11) as u8).collect();
        let transfer = if let Some(rx) = &mut receiver {
            rx.next().ok_or("missing transfer")?
        } else {
            let t = bridge.with_ash(|ash| ash.upload(&bytes)?.export())??;
            if mode == Some("--producer") {
                #[cfg(target_os = "linux")]
                {
                    let socket = UnixDatagram::from(std::io::stdin().as_fd().try_clone_to_owned()?);
                    ipc::send(&socket, t)?;
                }
                #[cfg(windows)]
                win32::send(t)?;
                continue;
            }
            t
        };
        // The producer has dropped. Only the handle retains the initialized payload.
        let src = unsafe { bridge.import(transfer)? };
        let dst = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&src, 0, &dst, 0, size);
        queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        dst.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()??;
        if *dst.get_mapped_range(..)? != bytes[..] {
            return Err("imported bytes differ".into());
        }
        dst.unmap();
        println!("ash → opaque handle → wgpu: {size} bytes verified");
    }
    Ok(())
}

#[cfg(all(test, any(windows, target_os = "linux")))]
#[tokio::test]
#[ignore = "requires a Vulkan device supporting opaque handle export and import"]
async fn external_buffer_round_trip() {
    round_trip(None).await.unwrap();
}

#[cfg(target_vendor = "apple")]
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    use raw_gpu_handle::{BorrowNative, External, Import};
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::METAL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = instance.request_adapter(&Default::default()).await?;
    let (device, queue) = adapter.request_device(&Default::default()).await?;
    let bytes: Vec<u8> = (0..148 * 19).map(|i| (i * 37 + 5) as u8).collect();
    let bridge = raw_gpu_handle_wgpu::Device(&device);
    // Both constructors copy the input while bytes is live. Only the newly
    // created resources escape the callback, never the borrowed device.
    let (texture, buffer) = unsafe {
        bridge.with_native(|d: &metal::DeviceRef| {
            let desc = metal::TextureDescriptor::new();
            desc.set_texture_type(metal::MTLTextureType::D2);
            desc.set_width(37);
            desc.set_height(19);
            desc.set_pixel_format(metal::MTLPixelFormat::RGBA8Unorm);
            desc.set_storage_mode(metal::MTLStorageMode::Shared);
            desc.set_usage(metal::MTLTextureUsage::ShaderRead);
            let t = d.new_texture(&desc);
            t.replace_region(
                metal::MTLRegion::new_2d(0, 0, 37, 19),
                0,
                bytes.as_ptr().cast(),
                148,
            );
            let b = d.new_buffer_with_data(
                bytes.as_ptr().cast(),
                bytes.len() as _,
                metal::MTLResourceOptions::StorageModeShared,
            );
            (t, b)
        })
    }
    .ok_or("no Metal device")?;
    // Fully written shared storage with no aliases or pending GPU work.
    let texture = unsafe {
        bridge.import(External {
            descriptor: (),
            handle: texture,
        })?
    };
    let buffer = unsafe {
        bridge.import(External {
            descriptor: (),
            handle: buffer,
        })?
    };
    let offset = 256 * 19;
    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: offset + buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &dst,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    enc.copy_buffer_to_buffer(&buffer, 0, &dst, offset, buffer.size());
    queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    dst.map_async(wgpu::MapMode::Read, .., move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()??;
    let mapped = dst.get_mapped_range(..)?;
    let (pixels, data) = mapped.split_at(offset as usize);
    if data != bytes
        || pixels
            .as_chunks::<256>()
            .0
            .iter()
            .zip(bytes.as_chunks::<148>().0.iter())
            .any(|(row, expected)| &row[..148] != expected)
    {
        return Err("Metal import readback mismatch".into());
    }
    println!(
        "Metal → wgpu: verified 37 × 19 RGBA8 texture and {} buffer bytes",
        bytes.len()
    );
    Ok(())
}
