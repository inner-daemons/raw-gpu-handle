//! Integration tests for `raw-gpu-handle-wgpu` covering buffer interop,
//! RGBA texture interop, DMA-BUF interop, and WebGPU `ExternalTexture`
//! descriptor building & NV12 zero-copy rendering.

use raw_gpu_handle::{
    ColorInfo, DRM_FORMAT_MOD_LINEAR, DeviceId, MAX_PLANES, MemoryDescriptor, MemoryHandleKind,
    PlaneLayout, RawFdHandle, RawMemoryHandle, TextureDescriptor, TextureDimension, TextureFormat,
    TextureLayout, TextureTiling, TextureUsage, VisibleRect,
};

fn get_interop_adapter() -> Option<(wgpu::Adapter, raw_gpu_handle_wgpu::AdapterCapabilities)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    adapters.into_iter().find_map(|a| {
        let caps = raw_gpu_handle_wgpu::adapter_capabilities(&a);
        caps.supports_external_memory().then_some((a, caps))
    })
}

#[test]
fn external_texture_descriptor_builder_nv12_crop() {
    let dummy_handle = RawMemoryHandle::OpaqueFd(RawFdHandle::new(3).unwrap());
    let desc = TextureDescriptor {
        memory: MemoryDescriptor {
            handle: dummy_handle,
            device_id: DeviceId::new(),
            allocation_size: 4096,
            offset: 0,
            size: 4096,
            alignment: 256,
            dedicated: true,
        },
        width: 1920,
        height: 1088,
        depth_or_array_layers: 1,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Nv12,
        tiling: TextureTiling::Optimal,
        usage: TextureUsage::TEXTURE_BINDING,
        layout: TextureLayout::ShaderReadOnly,
        plane_count: 0,
        planes: [PlaneLayout::default(); MAX_PLANES],
        color_info: Some(ColorInfo::BT709_LIMITED),
        visible_rect: Some(VisibleRect::new(0, 0, 1920, 1080)),
    };

    let ext = raw_gpu_handle_wgpu::build_external_texture_descriptor(&desc, Some("hd-frame"))
        .expect("build ExternalTextureDescriptor");
    assert_eq!(ext.width, 1920);
    assert_eq!(ext.height, 1080);
    assert_eq!(ext.format, wgpu::ExternalTextureFormat::Nv12);
    assert_eq!(ext.num_planes(), 2);
    assert!((ext.sample_transform[0] - 1.0).abs() < 1e-6);
    assert!((ext.sample_transform[3] - (1080.0 / 1088.0)).abs() < 1e-6);
}

#[test]
fn wgpu_buffer_export_import_between_two_devices() {
    let Some((adapter, caps)) = get_interop_adapter() else {
        eprintln!("Skipping wgpu test: no external-memory-capable adapter");
        return;
    };
    let handle_kind = caps.preferred_memory_handle_kind().unwrap();

    let (dev_a, queue_a) =
        raw_gpu_handle_wgpu::create_device(&adapter, &wgpu::DeviceDescriptor::default())
            .expect("create device A");
    let (dev_b, queue_b) =
        raw_gpu_handle_wgpu::create_device(&adapter, &wgpu::DeviceDescriptor::default())
            .expect("create device B");

    assert_eq!(
        raw_gpu_handle_wgpu::device_id(&dev_a),
        raw_gpu_handle_wgpu::device_id(&dev_b)
    );

    let data: [u8; 256] = core::array::from_fn(|i| i as u8);
    let exported = raw_gpu_handle_wgpu::create_exportable_buffer(
        &dev_a,
        &wgpu::BufferDescriptor {
            label: Some("export-buf"),
            size: data.len() as u64,
            usage: wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        },
        handle_kind,
    )
    .expect("create exportable buffer");

    queue_a.write_buffer(exported.buffer(), 0, &data);
    queue_a.submit([]);
    dev_a.poll(wgpu::PollType::wait_indefinitely()).unwrap();

    let imported = unsafe {
        raw_gpu_handle_wgpu::import_buffer(
            &dev_b,
            &exported.descriptor(),
            wgpu::BufferUsages::COPY_SRC,
            Some("import-buf"),
        )
    }
    .expect("import buffer");

    let staging = dev_b.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"),
        size: data.len() as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = dev_b.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_buffer_to_buffer(&imported, 0, &staging, 0, data.len() as u64);
    queue_b.submit([enc.finish()]);

    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    dev_b.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = slice.get_mapped_range().unwrap();
    assert_eq!(&mapped[..], &data[..]);
}

#[test]
fn wgpu_rgba_and_dmabuf_texture_export_import() {
    let Some((adapter, caps)) = get_interop_adapter() else {
        return;
    };

    let (dev_a, queue_a) =
        raw_gpu_handle_wgpu::create_device(&adapter, &wgpu::DeviceDescriptor::default())
            .expect("create device A");
    let (dev_b, queue_b) =
        raw_gpu_handle_wgpu::create_device(&adapter, &wgpu::DeviceDescriptor::default())
            .expect("create device B");

    let mut cases = vec![(
        caps.preferred_memory_handle_kind().unwrap(),
        TextureTiling::Optimal,
    )];
    if caps.supports_dmabuf_export() {
        let tiling = if caps.vulkan.is_some_and(|v| v.drm_format_modifier) {
            TextureTiling::DrmModifier(DRM_FORMAT_MOD_LINEAR)
        } else {
            TextureTiling::Linear
        };
        cases.push((MemoryHandleKind::DmaBufFd, tiling));
    }

    const W: u32 = 64;
    const H: u32 = 32;
    let pixels: Vec<u8> = (0..(W * H * 4)).map(|i| ((i * 17 + 3) % 256) as u8).collect();

    for (handle_kind, tiling) in cases {
        let mut exported = raw_gpu_handle_wgpu::create_exportable_texture(
            &dev_a,
            &wgpu::TextureDescriptor {
                label: Some("shared-tex"),
                size: wgpu::Extent3d {
                    width: W,
                    height: H,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            tiling,
            handle_kind,
        )
        .expect("create exportable texture");

        queue_a.write_texture(
            exported.texture().as_image_copy(),
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(W * 4),
                rows_per_image: Some(H),
            },
            wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
        );
        queue_a.submit([]);
        dev_a.poll(wgpu::PollType::wait_indefinitely()).unwrap();

        // After queue.write_texture on wgpu Vulkan, the texture is left in COPY_DST (TRANSFER_DST_OPTIMAL).
        exported.set_layout(TextureLayout::TransferDst);

        let imported = unsafe {
            raw_gpu_handle_wgpu::import_texture(
                &dev_b,
                &exported.descriptor(),
                wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING,
                Some("imported-tex"),
            )
        }
        .expect("import texture into device B");

        let readback = dev_b.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: pixels.len() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = dev_b.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_texture_to_buffer(
            imported.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(W * 4),
                    rows_per_image: Some(H),
                },
            },
            wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
        );
        queue_b.submit([enc.finish()]);

        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        dev_b.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mapped = slice.get_mapped_range().unwrap();
        assert_eq!(&mapped[..], &pixels[..]);
    }
}
