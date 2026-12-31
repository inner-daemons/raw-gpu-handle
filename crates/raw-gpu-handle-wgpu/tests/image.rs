#![cfg(any(windows, target_os = "linux"))]

use ash::vk;
use raw_gpu_handle::{Export, Import};
use raw_gpu_handle_wgpu as bridge;

// No other thread uses the queue. Complete each submission before destroying
// its command pool or transferring ownership of the external allocation.
unsafe fn submit(hal: &wgpu::hal::vulkan::Device, record: impl FnOnce(vk::CommandBuffer)) {
    let d = hal.raw_device();
    unsafe {
        let pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(hal.queue_family_index()),
                None,
            )
            .unwrap();
        let cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        d.begin_command_buffer(cmd, &Default::default()).unwrap();
        record(cmd);
        d.end_command_buffer(cmd).unwrap();
        let queue = hal.raw_queue();
        d.queue_submit(
            queue,
            &[vk::SubmitInfo::default().command_buffers(&[cmd])],
            vk::Fence::null(),
        )
        .unwrap();
        d.queue_wait_idle(queue).unwrap();
        d.destroy_command_pool(pool, None);
    }
}

#[tokio::test]
#[ignore = "requires Vulkan external RGBA8 images"]
async fn import_external_pixels() {
    check_pixels(Path::Ash).await
}

#[tokio::test]
#[ignore = "requires Vulkan external RGBA8 images"]
async fn copy_into_wgpu_texture() {
    check_pixels(Path::Copy).await
}

#[tokio::test]
#[ignore = "requires external sampled RGBA8 images"]
async fn zero_copy_wgpu_texture() {
    check_pixels(Path::Direct).await
}

#[derive(PartialEq)]
enum Path {
    Ash,
    Copy,
    Direct,
}

async fn check_pixels(path: Path) {
    let (device, queue) = open_device().await;
    // The guard pins all Vulkan objects. No wgpu calls or concurrent queue
    // submissions occur while ash records and submits these commands.
    unsafe {
        let hal = device.as_hal::<wgpu::hal::vulkan::Api>().unwrap();
        let d = hal.raw_device();
        let instance = hal.shared_instance().raw_instance();
        let physical = hal.raw_physical_device();
        let owner = raw_gpu_handle_ash::Device::new(instance, physical, d);
        let family = hal.queue_family_index();
        let external = vk::QUEUE_FAMILY_EXTERNAL;
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let general = vk::ImageLayout::GENERAL;
        let stages = vk::PipelineStageFlags::ALL_COMMANDS;
        let barrier = vk::ImageMemoryBarrier::default()
            .subresource_range(range)
            .old_layout(general)
            .new_layout(general);
        let src = if path == Path::Direct {
            owner.create_sampled_image(17, 9)
        } else {
            owner.create_image(17, 9)
        }
        .unwrap();
        submit(&hal, |cmd| {
            d.cmd_pipeline_barrier(
                cmd,
                stages,
                stages,
                Default::default(),
                &[],
                &[],
                &[barrier
                    .image(src.raw())
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .src_queue_family_index(family)
                    .dst_queue_family_index(family)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
            );
            d.cmd_clear_color_image(
                cmd,
                src.raw(),
                general,
                &vk::ClearColorValue {
                    float32: [1., 0., 1., 1.],
                },
                &[range],
            );
            d.cmd_pipeline_barrier(
                cmd,
                stages,
                stages,
                Default::default(),
                &[],
                &[],
                &[barrier
                    .image(src.raw())
                    .src_queue_family_index(family)
                    .dst_queue_family_index(external)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
            );
        });
        let transfer = src.export().unwrap();
        if path != Path::Ash {
            #[cfg(target_os = "linux")]
            if std::env::var_os("RGH_IMAGE_CHILD").is_some() {
                use std::os::{fd::AsFd, unix::net::UnixDatagram};
                let tx = UnixDatagram::from(std::io::stdin().as_fd().try_clone_to_owned().unwrap());
                raw_gpu_handle_ash::ipc::send_image(&tx, transfer).unwrap();
                return;
            }
            let texture = if path == Path::Direct {
                let image = owner.import(transfer).unwrap();
                let original = image.raw();
                let texture = bridge::Device(&device).acquire_image(image).unwrap();
                let guard = texture.as_hal::<wgpu::hal::vulkan::Api>().unwrap();
                assert_eq!(original, guard.raw_handle());
                drop(guard);
                texture
            } else {
                bridge::Device(&device)
                    .copy_external_image(&queue, transfer)
                    .unwrap()
            };
            drop(hal);
            verify_texture(&device, &queue, texture, &[255, 0, 255, 255].repeat(17 * 9));
            return;
        }
        let dst = owner.import(transfer).unwrap();
        let size = 17 * 9 * 4;
        let buffer = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST),
                None,
            )
            .unwrap();
        let req = d.get_buffer_memory_requirements(buffer);
        let props = instance.get_physical_device_memory_properties(physical);
        let index = props
            .memory_types_as_slice()
            .iter()
            .enumerate()
            .position(|(i, m)| {
                req.memory_type_bits & (1 << i) != 0
                    && m.property_flags.contains(
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
            })
            .unwrap();
        let mem = d
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(index as u32),
                None,
            )
            .unwrap();
        d.bind_buffer_memory(buffer, mem, 0).unwrap();
        submit(&hal, |cmd| {
            d.cmd_pipeline_barrier(
                cmd,
                stages,
                stages,
                Default::default(),
                &[],
                &[],
                &[barrier
                    .image(dst.raw())
                    .src_queue_family_index(external)
                    .dst_queue_family_index(family)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
            );
            let region = vk::BufferImageCopy::default()
                .image_extent(vk::Extent3D {
                    width: 17,
                    height: 9,
                    depth: 1,
                })
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                );
            d.cmd_copy_image_to_buffer(cmd, dst.raw(), general, buffer, &[region]);
            d.cmd_pipeline_barrier(
                cmd,
                stages,
                vk::PipelineStageFlags::HOST,
                Default::default(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)],
                &[],
                &[],
            );
        });
        let ptr = d.map_memory(mem, 0, size, Default::default()).unwrap();
        let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), size as usize).to_vec();
        d.unmap_memory(mem);
        d.destroy_buffer(buffer, None);
        d.free_memory(mem, None);
        assert_eq!(bytes, [255, 0, 255, 255].repeat(17 * 9));
    }
}

async fn open_device() -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
    adapters
        .iter()
        .find_map(|a| bridge::open(a, &Default::default()).ok())
        .unwrap()
}

// The caller supplies a fully released image from this test's trusted producer.
fn verify_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: wgpu::Texture,
    expected: &[u8],
) {
    {
        assert!(
            texture
                .usage()
                .contains(wgpu::TextureUsages::TEXTURE_BINDING)
        );
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256 * u64::from(texture.height()),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        queue.submit([encoder.finish()]).unwrap();
        buffer.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let width = texture.width() as usize * 4;
        assert_eq!(expected.len(), width * texture.height() as usize);
        for (row, want) in buffer
            .get_mapped_range(..)
            .unwrap()
            .as_chunks::<256>()
            .0
            .iter()
            .zip(expected.chunks_exact(width))
        {
            assert_eq!(&row[..width], want);
        }
    }
}

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires external RGBA8 images across two Vulkan processes"]
async fn child_image_to_wgpu() {
    check_child("zero_copy_wgpu_texture", &[255, 0, 255, 255].repeat(17 * 9)).await;
}

fn snapshot_bytes() -> Vec<u8> {
    (0..37 * 19 * 4).map(|i| (i * 17 + i / 13) as u8).collect()
}

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires external sampled images across two wgpu processes"]
async fn child_wgpu_snapshot() {
    check_child("wgpu_snapshot_survives_overwrite", &snapshot_bytes()).await;
}

#[cfg(target_os = "linux")]
async fn check_child(producer: &str, expected: &[u8]) {
    use std::{
        os::{fd::OwnedFd, unix::net::UnixDatagram},
        process::{Command, Stdio},
    };
    let (rx, tx) = UnixDatagram::pair().unwrap();
    let status = Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", producer])
        .env("RGH_IMAGE_CHILD", "1")
        .stdin(Stdio::from(OwnedFd::from(tx)))
        .status()
        .unwrap();
    assert!(status.success());
    rx.set_nonblocking(true).unwrap();
    let transfer = raw_gpu_handle_ash::ipc::receive_image(&rx).unwrap();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
    let adapter = bridge::matching_adapter(&adapters, transfer.descriptor.memory.id).unwrap();
    let (device, queue) = bridge::open(adapter, &Default::default()).unwrap();
    // Private socket pair inherited only by the known producer above.
    let texture = unsafe { bridge::Device(&device).import(transfer).unwrap() };
    verify_texture(&device, &queue, texture, expected);
}

#[tokio::test]
#[ignore = "requires Vulkan external sampled RGBA8 images"]
async fn wgpu_snapshot_survives_overwrite() {
    let (device, queue) = open_device().await;
    let size = wgpu::Extent3d {
        width: 37,
        height: 19,
        depth_or_array_layers: 1,
    };
    let desc = wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    };
    let src = device.create_texture(&desc);
    let bytes = snapshot_bytes();
    let write = |data: &[u8]| {
        queue.write_texture(
            src.as_image_copy(),
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(148),
                rows_per_image: None,
            },
            size,
        )
    };
    write(&bytes);
    let bridge = bridge::Device(&device);
    // Single queue user, all texels written. The snapshot is released and
    // complete before the original is overwritten.
    let transfer = unsafe { bridge.export_texture(&queue, &src) }.unwrap();
    write(&vec![0; bytes.len()]);
    #[cfg(target_os = "linux")]
    if std::env::var_os("RGH_IMAGE_CHILD").is_some() {
        use std::os::{fd::AsFd, unix::net::UnixDatagram};
        queue.submit([]).unwrap();
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let tx = UnixDatagram::from(std::io::stdin().as_fd().try_clone_to_owned().unwrap());
        raw_gpu_handle_ash::ipc::send_image(&tx, transfer).unwrap();
        return;
    }
    let imported = unsafe { bridge.import(transfer) }.unwrap();
    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256 * 19 * 2,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    for (offset, texture) in [(0, &imported), (256 * 19, &src)] {
        enc.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &dst,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(256),
                    rows_per_image: None,
                },
            },
            size,
        );
    }
    queue.submit([enc.finish()]).unwrap();
    dst.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = dst.get_mapped_range(..).unwrap();
    for (row, data) in mapped.as_chunks::<256>().0.iter().enumerate() {
        if row < 19 {
            assert_eq!(&data[..148], &bytes[row * 148..(row + 1) * 148]);
        } else {
            assert_eq!(&data[..148], &[0; 148]);
        }
    }
}

#[tokio::test]
#[ignore = "requires external storage buffers and sampled images"]
async fn shader_reads_snapshot_and_updates_imported_storage() {
    let (device, queue) = open_device().await;
    let bridge = bridge::Device(&device);
    let src = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 64,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let data: Vec<_> = (0u32..16).flat_map(u32::to_le_bytes).collect();
    queue.write_buffer(&src, 0, &data);
    let size = wgpu::Extent3d {
        width: 4,
        height: 4,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
        mip_level_count: 1,
        sample_count: 1,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        texture.as_image_copy(),
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16),
            rows_per_image: None,
        },
        size,
    );
    // All operations are serialized on this device. Both snapshots own
    // independent memory and have completed their EXTERNAL release.
    let transfer = unsafe { bridge.export_buffer(&queue, &src) }.unwrap();
    let pixels = unsafe { bridge.export_texture(&queue, &texture) }.unwrap();
    src.destroy();
    texture.destroy();
    #[cfg(target_os = "linux")]
    let transfer = {
        use raw_gpu_handle_ash::ipc;
        let (a, b) = std::os::unix::net::UnixDatagram::pair().unwrap();
        ipc::send_typed(&a, transfer).unwrap();
        ipc::receive_typed::<raw_gpu_handle::vulkan::Storage>(&b).unwrap()
    };
    let buffer = unsafe { bridge.import(transfer) }.unwrap();
    let image = unsafe { bridge.import(pixels) }.unwrap();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            r#"
        @group(0) @binding(0) var<storage, read_write> words: array<u32>;
        @group(0) @binding(1) var pixels: texture_2d<f32>;
        @compute @workgroup_size(4,4)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            let i = id.y * 4u + id.x;
            let red = textureLoad(pixels, vec2<i32>(id.xy), 0).r;
            words[i] = 3u * words[i] + u32(round(red * 255.0)) + 7u;
        }
    "#
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let view = image.create_view(&Default::default());
    let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&view),
            },
        ],
    });
    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&buffer, 0, &dst, 0, 64);
    queue.submit([enc.finish()]).unwrap();
    dst.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let expected: Vec<_> = (0u32..16).flat_map(|i| (4 * i + 7).to_le_bytes()).collect();
    assert_eq!(&*dst.get_mapped_range(..).unwrap(), expected);
}

#[tokio::test]
#[ignore = "requires Vulkan external storage buffers"]
async fn batched_storage_preserves_order_and_sizes() {
    let (device, queue) = open_device().await;
    let bridge = bridge::Device(&device);
    let make = |size, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let sizes = [68, 4, 4096, 12];
    let mut expected = Vec::new();
    let mut inputs = Vec::new();
    for (i, size) in sizes.into_iter().enumerate() {
        let src = make(
            size,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let bytes: Vec<_> = (0..size).map(|j| (j * 13 + 17 * i as u64) as u8).collect();
        queue.write_buffer(&src, 0, &bytes);
        expected.extend(bytes);
        inputs.push(src);
    }
    let invalid = make(8, wgpu::BufferUsages::COPY_DST);
    // Single queue user with exclusive, fully initialized sources.
    let transfers = unsafe {
        assert!(bridge.export_buffers(&queue, &[]).unwrap().is_empty());
        assert!(bridge.import_buffers(vec![]).unwrap().is_empty());
        assert!(matches!(
            bridge.export_buffers(&queue, &[&inputs[0], &invalid]),
            Err(bridge::Error::BufferProfile)
        ));
        bridge
            .export_buffers(&queue, &inputs.iter().collect::<Vec<_>>())
            .unwrap()
    };
    drop(inputs);
    let imported = unsafe { bridge.import_buffers(transfers) }.unwrap();
    assert_eq!(imported.len(), sizes.len());
    let dst = make(
        expected.len() as u64,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut offset = 0;
    for (buffer, size) in imported.iter().zip(sizes) {
        assert_eq!(buffer.size(), size);
        encoder.copy_buffer_to_buffer(buffer, 0, &dst, offset, size);
        offset += size;
    }
    queue.submit([encoder.finish()]).unwrap();
    dst.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert_eq!(&*dst.get_mapped_range(..).unwrap(), expected);
}
