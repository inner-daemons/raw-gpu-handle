#![cfg(any(windows, target_os = "linux"))]

use ash::vk;
use raw_gpu_handle::Semaphore;
use raw_gpu_handle_ash::{Device, EXTENSION, SEMAPHORE_EXTENSION, SEMAPHORE_KIND};

// Separate from the memory-only tests. Set RGH_REQUIRE_SEMAPHORE to make
// absence of the requested driver capability a hard failure.
fn unsupported(reason: &str) {
    assert!(
        std::env::var_os("RGH_REQUIRE_SEMAPHORE").is_none(),
        "{reason}"
    );
    eprintln!("Skipping semaphore operation: {reason}");
}

#[test]
#[ignore = "requires Vulkan external semaphore support"]
fn binary_payload() {
    exercise(Semaphore::Binary)
}

#[test]
#[ignore = "requires Vulkan 1.2 external timeline support"]
fn timeline_payload() {
    exercise(Semaphore::Timeline(42))
}

fn exercise(kind: Semaphore) {
    // All Vulkan objects belong to one device and all access is serialized.
    unsafe {
        let entry = ash::Entry::load().unwrap();
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let instance = entry
            .create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
            .unwrap();
        let physical = instance
            .enumerate_physical_devices()
            .unwrap()
            .into_iter()
            .find(|&p| {
                let exts = instance.enumerate_device_extension_properties(p).unwrap();
                instance.get_physical_device_properties(p).api_version >= vk::API_VERSION_1_2
                    && [EXTENSION, SEMAPHORE_EXTENSION].iter().all(|name| {
                        exts.iter()
                            .any(|e| e.extension_name_as_c_str() == Ok(*name))
                    })
            });
        let Some(p) = physical else {
            instance.destroy_instance(None);
            return unsupported("no Vulkan 1.2 adapter with both extensions");
        };
        let mut features = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        instance.get_physical_device_features2(
            p,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut features),
        );
        let timeline = kind != Semaphore::Binary;
        if timeline && features.timeline_semaphore == 0 {
            instance.destroy_instance(None);
            return unsupported("no timeline feature");
        }
        let family = instance
            .get_physical_device_queue_family_properties(p)
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .unwrap() as u32;
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.0])];
        let extensions = [EXTENSION.as_ptr(), SEMAPHORE_EXTENSION.as_ptr()];
        let mut info = vk::DeviceCreateInfo::default()
            .enabled_extension_names(&extensions)
            .queue_create_infos(&queues);
        if timeline {
            info = info.push_next(&mut features)
        }
        let raw = instance.create_device(p, &info, None).unwrap();
        let device = Device::new(&instance, p, &raw);
        let required = vk::ExternalSemaphoreFeatureFlags::IMPORTABLE
            | vk::ExternalSemaphoreFeatureFlags::EXPORTABLE;
        if !device.semaphore_capabilities(kind).contains(required) {
            raw.destroy_device(None);
            instance.destroy_instance(None);
            return unsupported("no opaque import/export for this kind");
        }
        let mut ty =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(SEMAPHORE_KIND);
        let mut source = vk::SemaphoreCreateInfo::default().push_next(&mut export);
        if timeline {
            source = source.push_next(&mut ty)
        }
        let a = raw.create_semaphore(&source, None).unwrap();
        let mut ty2 =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let mut dest = vk::SemaphoreCreateInfo::default();
        if timeline {
            dest = dest.push_next(&mut ty2)
        }
        let b = raw.create_semaphore(&dest, None).unwrap();
        let transfer = device.export_semaphore(a, kind).unwrap();
        #[cfg(target_os = "linux")]
        let transfer = {
            use raw_gpu_handle_ipc as ipc;
            let (tx, rx) = std::os::unix::net::UnixDatagram::pair().unwrap();
            ipc::send_semaphore(&tx, transfer).unwrap();
            ipc::receive_semaphore(&rx).unwrap()
        };
        assert_eq!(device.import_semaphore(b, transfer).unwrap(), kind);
        match kind {
            Semaphore::Binary => {
                let queue = raw.get_device_queue(family, 0);
                let fence = raw.create_fence(&Default::default(), None).unwrap();
                raw.queue_submit(
                    queue,
                    &[vk::SubmitInfo::default().signal_semaphores(&[a])],
                    vk::Fence::null(),
                )
                .unwrap();
                raw.queue_submit(
                    queue,
                    &[vk::SubmitInfo::default()
                        .wait_semaphores(&[b])
                        .wait_dst_stage_mask(&[vk::PipelineStageFlags::ALL_COMMANDS])],
                    fence,
                )
                .unwrap();
                raw.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
                raw.destroy_fence(fence, None);
            }
            Semaphore::Timeline(value) => {
                raw.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(a).value(value))
                    .unwrap();
                raw.wait_semaphores(
                    &vk::SemaphoreWaitInfo::default()
                        .semaphores(&[b])
                        .values(&[value]),
                    5_000_000_000,
                )
                .unwrap();
                assert_eq!(raw.get_semaphore_counter_value(b).unwrap(), value);
            }
        }
        raw.device_wait_idle().unwrap();
        raw.destroy_semaphore(b, None);
        raw.destroy_semaphore(a, None);
        raw.destroy_device(None);
        instance.destroy_instance(None);
    }
}
