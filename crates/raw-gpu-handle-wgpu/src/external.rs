use raw_gpu_handle::vulkan::Opaque;
use raw_gpu_handle::{Buffer, Import};
use raw_gpu_handle_ash::{Dedicated, Transfer};
use wgpu::hal::vulkan::Api;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("no Vulkan adapter matches both the source device and driver UUIDs")]
    NoMatchingAdapter,
    #[error(transparent)]
    Submit(#[from] SubmitError),
    #[error("requires binary external semaphore support on this device")]
    BinaryUnsupported,
    #[error("expected nonempty COPY_SRC buffer with a multiple of four bytes")]
    BufferProfile,
    #[error(
        "expected a single-layer, single-level, single-sample RGBA8Unorm 2D texture with COPY_SRC usage"
    )]
    TextureProfile,
    #[error("invalid or unsupported RGBA8 dimensions")]
    ImageSize,
    #[error("waiting for the image copy failed: {0:?}")]
    Poll(wgpu::PollError),
    #[error("requires Vulkan 1.1 and the platform external memory extension")]
    Unsupported,
    #[error("opening HAL device failed: {0:?}")]
    Open(wgpu::hal::DeviceError),
    #[error(transparent)]
    Request(#[from] wgpu::RequestDeviceError),
    #[error("unsupported features were requested: {0}")]
    UnsupportedFeatures(wgpu::Features),
    #[error("experimental features were requested but not enabled: {0}")]
    ExperimentalFeaturesNotEnabled(wgpu::Features),
    #[error("requested {name} of {requested} exceeds the adapter limit of {allowed}")]
    LimitExceeded {
        name: &'static str,
        requested: u64,
        allowed: u64,
    },
    #[error(transparent)]
    Vulkan(#[from] raw_gpu_handle_ash::Error),
    #[error("buffer exceeds wgpu device limits")]
    TooLarge,
}

/// Query Vulkan identity without opening a device. Adapter indices and
/// display names may differ between processes.
pub fn adapter_id(adapter: &wgpu::Adapter) -> Option<raw_gpu_handle::DeviceId> {
    let hal = unsafe { adapter.as_hal::<Api>()? };
    if hal.physical_device_capabilities().properties().api_version < ash::vk::API_VERSION_1_1 {
        return None;
    }
    Some(unsafe {
        raw_gpu_handle_ash::physical_device_id(
            hal.shared_instance().raw_instance(),
            hal.raw_physical_device(),
        )
    })
}

/// Find a matching Vulkan adapter before importing external resources.
/// Opening it and checking resource-specific capabilities are separate steps.
pub fn matching_adapter(
    adapters: &[wgpu::Adapter],
    source: raw_gpu_handle::DeviceId,
) -> Result<&wgpu::Adapter, Error> {
    adapters
        .iter()
        .find(|a| adapter_id(a) == Some(source))
        .ok_or(Error::NoMatchingAdapter)
}

/// Open a wgpu device with opaque handle support, using the features, limits
/// and other settings in `desc`. Synchronization extensions are independent
/// and deliberately not requested. Features or limits that the adapter does
/// not support are rejected before the device is opened. Unlike
/// `request_device`, raising only a per-vertex or per-fragment storage limit
/// does not raise the per-shader-stage limit, so set both.
pub fn open(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Result<(wgpu::Device, wgpu::Queue), Error> {
    open_with_extensions(adapter, desc, false)
}

/// Like [`open`], but also request external semaphore support. This does not
/// enable timeline features or arrange queue waits on the caller's behalf.
pub fn open_with_semaphores(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Result<(wgpu::Device, wgpu::Queue), Error> {
    open_with_extensions(adapter, desc, true)
}

/// An adapter under `STRICT_WEBGPU_COMPLIANCE` reports zero for native-only
/// limits. Zero them in the request too, as `request_device` does.
fn match_native_limits<'a>(
    limits: &wgpu::Limits,
    desc: &wgpu::DeviceDescriptor<'a>,
) -> wgpu::DeviceDescriptor<'a> {
    let mut desc = desc.clone();
    let mut without_native = limits.clone();
    without_native.zero_native_only();
    if without_native == *limits {
        desc.required_limits.zero_native_only();
    }
    desc
}

/// Opening through the HAL skips the checks made by `request_device`, so
/// repeat the feature and limit checks here.
fn check_descriptor(
    features: wgpu::Features,
    limits: &wgpu::Limits,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Result<(), Error> {
    let missing = desc.required_features - features;
    if !missing.is_empty() {
        return Err(Error::UnsupportedFeatures(missing));
    }
    let experimental = desc.required_features & wgpu::Features::all_experimental_mask();
    if !experimental.is_empty() && !desc.experimental_features.is_enabled() {
        return Err(Error::ExperimentalFeaturesNotEnabled(experimental));
    }
    let mut result = Ok(());
    desc.required_limits
        .check_limits_with_fail_fn(limits, true, |name, requested, allowed| {
            result = Err(Error::LimitExceeded {
                name,
                requested,
                allowed,
            })
        });
    result
}

fn open_with_extensions(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
    sync: bool,
) -> Result<(wgpu::Device, wgpu::Queue), Error> {
    let desc = &match_native_limits(&adapter.limits(), desc);
    let mut extensions = vec![raw_gpu_handle_ash::EXTENSION];
    if sync {
        extensions.push(raw_gpu_handle_ash::SEMAPHORE_EXTENSION)
    }
    let device = unsafe {
        let hal = adapter.as_hal::<Api>().ok_or(Error::Unsupported)?;
        let caps = hal.physical_device_capabilities();
        if caps.properties().api_version < ash::vk::API_VERSION_1_1
            || extensions.iter().any(|e| !caps.supports_extension(e))
        {
            return Err(Error::Unsupported);
        }
        check_descriptor(adapter.features(), &adapter.limits(), desc)?;
        hal.open_with_callback(
            desc.required_features,
            &desc.required_limits,
            &desc.memory_hints,
            Some(Box::new(move |args| {
                for extension in extensions.iter().copied() {
                    if !args.extensions.contains(&extension) {
                        args.extensions.push(extension)
                    }
                }
            })),
        )
        .map_err(Error::Open)?
    };
    // `device` was opened on this adapter with the features and limits in
    // `desc`, which were checked against the adapter's above.
    Ok(unsafe { adapter.create_device_from_hal::<Api>(device, desc)? })
}

use super::Device;
impl Device<'_> {
    /// Access the same Vulkan device for ash operations. Do not call back
    /// into wgpu from the closure while the HAL guard is held.
    pub fn with_ash<R>(
        &self,
        f: impl FnOnce(raw_gpu_handle_ash::Device<'_>) -> R,
    ) -> Result<R, Error> {
        let hal = unsafe { self.0.as_hal::<Api>() }.ok_or(Error::Unsupported)?;
        if !hal
            .enabled_device_extensions()
            .contains(&raw_gpu_handle_ash::EXTENSION)
        {
            return Err(Error::Unsupported);
        }
        let device = unsafe {
            raw_gpu_handle_ash::Device::new(
                hal.shared_instance().raw_instance(),
                hal.raw_physical_device(),
                hal.raw_device(),
            )
        };
        Ok(f(device))
    }
}

impl Import<Buffer<Dedicated>, Opaque> for Device<'_> {
    type Resource = wgpu::Buffer;
    type Error = Error;
    /// # Safety
    /// Supply an authentic, fully initialized ash transfer with no pending GPU
    /// work. Give wgpu exclusive access until the HAL object is destroyed.
    unsafe fn import(&self, transfer: Transfer) -> Result<wgpu::Buffer, Error> {
        let size = transfer.descriptor.region.length();
        let allocation_size = transfer.descriptor.memory.allocation_size;
        if size > self.0.limits().max_buffer_size {
            return Err(Error::TooLarge);
        }
        let (buffer, memory) =
            self.with_ash(|device| unsafe { device.import(transfer).map(|a| a.into_raw()) })??;
        let desc = wgpu::BufferDescriptor {
            label: Some("opaque handle import"),
            size,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        };
        // The ash profile binds dedicated memory at zero. wgpu takes over
        // destruction of both Vulkan objects and cannot map this buffer.
        unsafe {
            let managed =
                wgpu::hal::vulkan::Buffer::from_raw_managed(buffer, memory, 0, allocation_size);
            Ok(self.0.create_buffer_from_hal::<Api>(managed, &desc))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk;
    use raw_gpu_handle::BorrowNative;

    #[test]
    fn rejects_unsupported_descriptors() {
        let features = wgpu::Features::empty();
        let limits = wgpu::Limits::default();
        let mut desc = wgpu::DeviceDescriptor::default();
        assert!(check_descriptor(features, &limits, &desc).is_ok());
        desc.required_features = wgpu::Features::TIMESTAMP_QUERY;
        assert!(matches!(
            check_descriptor(features, &limits, &desc),
            Err(Error::UnsupportedFeatures(wgpu::Features::TIMESTAMP_QUERY))
        ));
        desc.required_features = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        assert!(matches!(
            check_descriptor(desc.required_features, &limits, &desc),
            Err(Error::ExperimentalFeaturesNotEnabled(_))
        ));
        desc.required_features = features;
        desc.required_limits.max_buffer_size += 1;
        assert!(matches!(
            check_descriptor(features, &limits, &desc),
            Err(Error::LimitExceeded {
                name: "max_buffer_size",
                ..
            })
        ));
    }

    #[test]
    fn zeroes_native_limits_only_for_zeroed_adapters() {
        let features = wgpu::Features::empty();
        let desc = wgpu::DeviceDescriptor::default();
        let mut limits = wgpu::Limits::default();
        assert_eq!(
            match_native_limits(&limits, &desc).required_limits,
            desc.required_limits
        );
        limits.zero_native_only();
        assert!(check_descriptor(features, &limits, &desc).is_err());
        let matched = match_native_limits(&limits, &desc);
        assert!(check_descriptor(features, &limits, &matched).is_ok());
    }

    #[test]
    fn rejects_alignment_below_adapter_minimum() {
        let limits = wgpu::Limits::default();
        let mut desc = wgpu::DeviceDescriptor::default();
        desc.required_limits.min_uniform_buffer_offset_alignment /= 2;
        assert!(matches!(
            check_descriptor(wgpu::Features::empty(), &limits, &desc),
            Err(Error::LimitExceeded {
                name: "min_uniform_buffer_offset_alignment",
                ..
            })
        ));
    }

    #[test]
    #[ignore = "requires Vulkan 1.1 with external memory"]
    fn native_handles_and_upload_errors() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapters = tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
        for adapter in &adapters {
            let hal = unsafe { adapter.as_hal::<Api>() }.unwrap();
            if !hal
                .physical_device_capabilities()
                .supports_extension(raw_gpu_handle_ash::SEMAPHORE_EXTENSION)
            {
                drop(hal);
                assert!(matches!(
                    open_with_semaphores(adapter, &Default::default()),
                    Err(Error::Unsupported)
                ));
            }
        }
        let (device, _queue) = adapters
            .iter()
            .find_map(|a| open(a, &Default::default()).ok())
            .unwrap();
        let wrapper = Device(&device);
        wrapper
            .with_ash(|d| {
                for bytes in [&[][..], &[1, 2, 3][..]] {
                    assert!(matches!(
                        d.upload(bytes),
                        Err(raw_gpu_handle_ash::Error::Size)
                    ));
                }
            })
            .unwrap();
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 64,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        // Only inspect identity while the guards are held.
        unsafe {
            wrapper
                .with_native(|q: &vk::Queue| assert_ne!(*q, vk::Queue::null()))
                .unwrap();
            wrapper
                .with_native(|d: &ash::Device| assert_ne!(d.handle(), vk::Device::null()))
                .unwrap();
            crate::Buffer(&buffer)
                .with_native(|b: &vk::Buffer| assert_ne!(*b, vk::Buffer::null()))
                .unwrap();
            buffer.destroy();
            assert!(
                crate::Buffer(&buffer)
                    .with_native(|_: &vk::Buffer| ())
                    .is_none()
            );
            crate::Texture(&texture)
                .with_native(|t: &vk::Image| assert_ne!(*t, vk::Image::null()))
                .unwrap();
        }
    }
}

mod image;
mod storage;

mod queue;
pub use queue::{Queue, SemaphorePoint, SubmitError};
mod binary;
pub use binary::PendingSubmission;
