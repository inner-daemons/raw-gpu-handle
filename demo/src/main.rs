#[cfg(not(any(windows, target_os = "linux", target_vendor = "apple")))]
fn main() {
    eprintln!(
        "The opaque handle demo requires Linux. Run cargo test --workspace for portable checks."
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
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
    let (device, queue) = adapters
        .iter()
        .find_map(|adapter| match bridge::open(adapter) {
            Ok(pair) => Some(pair),
            Err(e) => {
                eprintln!("{}: {e}", adapter.get_info().name);
                None
            }
        })
        .ok_or("no Vulkan adapter with opaque handle support")?;
    let bridge = bridge::Device(&device);
    #[cfg(target_os = "linux")]
    use raw_gpu_handle_ash::ipc;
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
    let receiver = if mode == Some("--ipc") {
        let (rx, tx) = UnixDatagram::pair()?;
        let status = Command::new(std::env::current_exe()?)
            .arg("--producer")
            .stdin(Stdio::from(OwnedFd::from(tx)))
            .status()?;
        if !status.success() {
            return Err("GPU producer failed".into());
        }
        rx.set_nonblocking(true)?;
        Some(rx)
    } else {
        None
    };
    #[cfg(windows)]
    if mode.is_some() {
        return Err("IPC mode requires Linux".into());
    }
    for size in [4, 68, 4096] {
        let bytes: Vec<u8> = (0..size).map(|i| (i * 37 + 11) as u8).collect();
        #[cfg(target_os = "linux")]
        let transfer = if let Some(rx) = &receiver {
            ipc::receive(rx)?
        } else {
            let t = bridge.with_ash(|ash| ash.upload(&bytes)?.export())??;
            if mode == Some("--producer") {
                let socket = UnixDatagram::from(std::io::stdin().as_fd().try_clone_to_owned()?);
                ipc::send(&socket, t)?;
                continue;
            }
            t
        };
        #[cfg(windows)]
        let transfer = bridge.with_ash(|ash| ash.upload(&bytes)?.export())??;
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
        if *dst.get_mapped_range(..) != bytes[..] {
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
    use raw_gpu_handle::BorrowNative;
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::METAL,
        ..Default::default()
    });
    let adapter = instance.request_adapter(&Default::default()).await?;
    let (device, _queue) = adapter.request_device(&Default::default()).await?;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Metal native access"),
        size: wgpu::Extent3d {
            width: 37,
            height: 19,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    // Read immutable metadata only. The native reference never escapes.
    let dimensions = unsafe {
        raw_gpu_handle_wgpu::Texture(&texture)
            .with_native(|t: &metal::TextureRef| (t.width(), t.height()))
    }
    .ok_or("no Metal texture")?;
    if dimensions != (37, 19) {
        return Err("unexpected native texture dimensions".into());
    }
    println!("wgpu → Metal: 37 × 19 texture verified");
    Ok(())
}
