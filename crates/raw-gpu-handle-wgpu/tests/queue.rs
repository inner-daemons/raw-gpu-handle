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
                bridge::open_with_semaphores(adapter, &Default::default()).ok()
            } else {
                bridge::open(adapter, &Default::default()).ok()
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

#[tokio::test]
#[ignore = "requires external semaphore and memory support on two logical devices"]
async fn two_device_handoff() {
    use raw_gpu_handle::Export;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
    let (adapter, (sender, tx)) = adapters
        .iter()
        .find_map(|adapter| {
            bridge::open_with_semaphores(adapter, &Default::default())
                .ok()
                .map(|p| (adapter, p))
        })
        .unwrap();
    let (receiver, rx) = bridge::open_with_semaphores(adapter, &Default::default()).unwrap();
    let producer = bridge::Device(&sender);

    for bytes in [b"one-shot", b"handoff!"] {
        // Host-coherent write and unmap precede both submissions. No queue
        // has used the allocation, so it needs no ownership transfer.
        let memory = producer
            .with_ash(|d| d.upload(bytes).unwrap().export().unwrap())
            .unwrap();
        let marker = sender.create_command_encoder(&Default::default()).finish();
        let (payload, sent) = unsafe { producer.signal_binary(&tx, [marker]) }.unwrap();
        verify_handoff(&receiver, &rx, memory, payload, bytes);
        drop(sent);
    }
}

#[tokio::test]
#[ignore = "requires Vulkan adapters"]
async fn match_source_by_device_and_driver() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let mut adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
    let sources: Vec<_> = adapters.iter().filter_map(bridge::adapter_id).collect();
    assert!(!sources.is_empty());
    eprintln!("checking {} Vulkan identities", sources.len());
    adapters.reverse();
    for id in sources {
        let adapter = bridge::matching_adapter(&adapters, id).unwrap();
        assert_eq!(bridge::adapter_id(adapter), Some(id));
        let one = std::slice::from_ref(adapter);
        let mut wrong = id;
        wrong.driver_uuid[0] ^= 1;
        assert!(matches!(
            bridge::matching_adapter(one, wrong),
            Err(bridge::Error::NoMatchingAdapter)
        ));
        let mut wrong = id;
        wrong.device_uuid[0] ^= 1;
        assert!(matches!(
            bridge::matching_adapter(one, wrong),
            Err(bridge::Error::NoMatchingAdapter)
        ));
    }
}

fn verify_handoff(
    receiver: &wgpu::Device,
    rx: &wgpu::Queue,
    memory: raw_gpu_handle::vulkan::Transfer,
    payload: raw_gpu_handle::vulkan::SemaphoreTransfer,
    bytes: &[u8; 8],
) {
    use raw_gpu_handle::Import;
    assert_eq!(memory.descriptor.memory.id, payload.descriptor.0);
    let consumer = bridge::Device(receiver);
    let src = unsafe { consumer.import(memory) }.unwrap();
    let dst = receiver.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 8,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut copy = receiver.create_command_encoder(&Default::default());
    copy.copy_buffer_to_buffer(&src, 0, &dst, 0, 8);
    // No intervening poll. Only the receiver waits on this payload.
    let received = unsafe { consumer.wait_binary(rx, [copy.finish()], payload) }.unwrap();
    dst.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
    received.finish().unwrap();
    assert_eq!(&*dst.get_mapped_range(..).unwrap(), bytes);
}

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires external semaphore and memory support in separate processes"]
async fn ipc_binary_handoff() {
    use raw_gpu_handle::Export;
    use raw_gpu_handle_ipc as ipc;
    use std::{
        os::{
            fd::{AsFd, OwnedFd},
            unix::net::UnixDatagram,
        },
        process::{Command, Stdio},
    };
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
    let bytes = b"ipc pair";
    if std::env::var_os("RGH_SIGNAL_CHILD").is_some() {
        let socket = UnixDatagram::from(std::io::stdin().as_fd().try_clone_to_owned().unwrap());
        let (sender, tx) = adapters
            .iter()
            .find_map(|a| bridge::open_with_semaphores(a, &Default::default()).ok())
            .unwrap();
        let producer = bridge::Device(&sender);
        let memory = producer
            .with_ash(|d| d.upload(bytes).unwrap().export().unwrap())
            .unwrap();
        let marker = sender.create_command_encoder(&Default::default()).finish();
        let (payload, sent) = unsafe { producer.signal_binary(&tx, [marker]) }.unwrap();
        ipc::send_with_semaphore(&socket, memory, payload).unwrap();
        sent.finish().unwrap();
        return;
    }
    let (parent, child) = UnixDatagram::pair().unwrap();
    let status = Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", "ipc_binary_handoff"])
        .env("RGH_SIGNAL_CHILD", "1")
        .stdin(Stdio::from(OwnedFd::from(child)))
        .status()
        .unwrap();
    assert!(status.success());
    // The private socket is inherited only by the known producer.
    parent.set_nonblocking(true).unwrap();
    let (memory, payload) = ipc::receive_with_semaphore::<
        raw_gpu_handle::Buffer<raw_gpu_handle::vulkan::Dedicated>,
    >(&parent)
    .unwrap();
    let adapter = bridge::matching_adapter(&adapters, memory.descriptor.memory.id).unwrap();
    let (device, queue) = bridge::open_with_semaphores(adapter, &Default::default()).unwrap();
    verify_handoff(&device, &queue, memory, payload, bytes);
}

#[tokio::test]
#[ignore = "requires Vulkan with timeline semaphores enabled"]
async fn timeline_queue() {
    use wgpu::hal::Device as _;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
    let (device, queue) = adapters
        .iter()
        .find_map(|a| bridge::open(a, &Default::default()).ok())
        .unwrap();
    let hal = unsafe { device.as_hal::<wgpu::hal::vulkan::Api>() }.unwrap();
    // Allocate an independent fence. wgpu retains exclusive control of its own timeline.
    let fence = unsafe { hal.create_fence() }.unwrap();
    let wgpu::hal::vulkan::Fence::TimelineSemaphore(handle) = &fence else {
        unsafe { hal.destroy_fence(fence) };
        panic!("wgpu did not enable timeline semaphores");
    };
    let point = |n| SemaphorePoint {
        handle: *handle,
        payload: Semaphore::Timeline(n),
    };
    let commands = || [device.create_command_encoder(&Default::default()).finish()];
    let synced = bridge::Queue(&queue);
    // Only this test submits to the queue and the fence outlives both submissions.
    let index = unsafe {
        synced.submit_synced(commands(), &[], &[point(3)]).unwrap();
        synced
            .submit_synced(commands(), &[point(3)], &[point(7)])
            .unwrap()
    };
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: Some(std::time::Duration::from_secs(10)),
        })
        .unwrap();
    let value = unsafe { hal.get_fence_value(&fence) }.unwrap();
    unsafe { hal.destroy_fence(fence) };
    assert_eq!(value, 7);
}
