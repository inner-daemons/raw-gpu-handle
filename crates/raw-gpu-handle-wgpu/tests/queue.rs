#![cfg(any(windows, target_os = "linux"))]

use ash::vk;
use raw_gpu_handle::Semaphore;
use raw_gpu_handle_wgpu::{self as bridge, SemaphorePoint};

#[tokio::test]
#[ignore = "requires Vulkan"]
async fn binary_queue() {
    let external = std::env::var_os("RGH_QUEUE_EXTERNAL").is_some();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
    let (device, queue) = adapters
        .iter()
        .find_map(|adapter| {
            if external {
                bridge::open_with_semaphores(adapter).ok()
            } else {
                bridge::open(adapter).ok()
            }
        })
        .expect("no compatible Vulkan adapter");
    let hal = unsafe { device.as_hal::<wgpu::hal::vulkan::Api>() }.unwrap();
    let raw = hal.raw_device();
    let mut export =
        vk::ExportSemaphoreCreateInfo::default().handle_types(raw_gpu_handle_ash::SEMAPHORE_KIND);
    let mut info = vk::SemaphoreCreateInfo::default();
    if external {
        let caps = bridge::Device(&device)
            .with_ash(|d| unsafe { d.semaphore_capabilities(Semaphore::Binary) })
            .unwrap();
        assert!(caps.contains(
            vk::ExternalSemaphoreFeatureFlags::IMPORTABLE
                | vk::ExternalSemaphoreFeatureFlags::EXPORTABLE
        ));
        info = info.push_next(&mut export);
    }
    let producer = unsafe { raw.create_semaphore(&info, None) }.unwrap();
    let consumer = if external {
        let other = unsafe { raw.create_semaphore(&Default::default(), None) }.unwrap();
        // Both semaphores are fresh and belong to this extension-enabled device.
        bridge::Device(&device)
            .with_ash(|d| unsafe {
                let payload = d.export_semaphore(producer, Semaphore::Binary).unwrap();
                assert_eq!(
                    d.import_semaphore(other, payload).unwrap(),
                    Semaphore::Binary
                );
            })
            .unwrap();
        other
    } else {
        producer
    };
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 8,
            usage,
            mapped_at_creation: false,
        })
    };
    let src = buffer(wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST);
    let mid = buffer(wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST);
    let dst = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let copy = |from: &wgpu::Buffer, to: &wgpu::Buffer| {
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(from, 0, to, 0, 8);
        enc.finish()
    };
    let point = |handle| SemaphorePoint {
        handle,
        payload: Semaphore::Binary,
    };
    let synced = bridge::Queue(&queue);
    queue.write_buffer(&src, 0, b"GPU sync");
    // A single queue user. No poll or CPU wait between signal and wait.
    let index = unsafe {
        synced
            .submit_synced([copy(&src, &mid)], &[], &[point(producer)])
            .unwrap();
        synced
            .submit_synced([copy(&mid, &dst)], &[point(consumer)], &[])
            .unwrap()
    };
    dst.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: Some(std::time::Duration::from_secs(10)),
        })
        .unwrap();
    assert_eq!(&*dst.get_mapped_range(..).unwrap(), b"GPU sync");
    unsafe {
        raw.destroy_semaphore(producer, None);
        if external {
            raw.destroy_semaphore(consumer, None)
        }
    }
}
