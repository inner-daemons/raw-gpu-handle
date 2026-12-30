//! Native access and external buffer import for wgpu.
use raw_gpu_handle::BorrowNative;

/// Borrow native texture handles only while wgpu's HAL guard is held.
/// Avoid reentering wgpu while inside the callback.
pub struct Texture<'a>(pub &'a wgpu::Texture);

#[cfg(any(
    target_os = "linux",
    target_os = "windows",
    target_os = "android",
    target_vendor = "apple"
))]
impl BorrowNative<ash::vk::Image> for Texture<'_> {
    unsafe fn with_native<R>(&self, f: impl FnOnce(&ash::vk::Image) -> R) -> Option<R> {
        let guard = unsafe { self.0.as_hal::<wgpu::hal::vulkan::Api>()? };
        Some(f(&unsafe { guard.raw_handle() }))
    }
}

#[cfg(target_vendor = "apple")]
impl BorrowNative<metal::TextureRef> for Texture<'_> {
    unsafe fn with_native<R>(&self, f: impl FnOnce(&metal::TextureRef) -> R) -> Option<R> {
        let guard = unsafe { self.0.as_hal::<wgpu::hal::metal::Api>()? };
        use foreign_types::ForeignTypeRef;
        // Both bindings refer to the same Objective-C MTLTexture protocol.
        let ptr = std::ptr::from_ref(guard.raw_handle()).cast_mut().cast();
        Some(f(unsafe { metal::TextureRef::from_ptr(ptr) }))
    }
}

#[cfg(any(windows, target_os = "linux"))]
mod external;
#[cfg(any(windows, target_os = "linux"))]
pub use external::*;

/// Scoped access to a wgpu device and its submission queue. Queue users must
/// externally serialize submissions with wgpu and every other queue user.
pub struct Device<'a>(pub &'a wgpu::Device);

#[cfg(any(
    target_os = "linux",
    target_os = "windows",
    target_os = "android",
    target_vendor = "apple"
))]
impl BorrowNative<ash::Device> for Device<'_> {
    unsafe fn with_native<R>(&self, f: impl FnOnce(&ash::Device) -> R) -> Option<R> {
        let guard = unsafe { self.0.as_hal::<wgpu::hal::vulkan::Api>()? };
        Some(f(guard.raw_device()))
    }
}

#[cfg(any(
    target_os = "linux",
    target_os = "windows",
    target_os = "android",
    target_vendor = "apple"
))]
impl BorrowNative<ash::vk::Queue> for Device<'_> {
    unsafe fn with_native<R>(&self, f: impl FnOnce(&ash::vk::Queue) -> R) -> Option<R> {
        let guard = unsafe { self.0.as_hal::<wgpu::hal::vulkan::Api>()? };
        Some(f(&guard.raw_queue()))
    }
}

#[cfg(target_vendor = "apple")]
impl BorrowNative<metal::DeviceRef> for Device<'_> {
    unsafe fn with_native<R>(&self, f: impl FnOnce(&metal::DeviceRef) -> R) -> Option<R> {
        let guard = unsafe { self.0.as_hal::<wgpu::hal::metal::Api>()? };
        use foreign_types::ForeignTypeRef;
        let ptr = objc2::rc::Retained::as_ptr(guard.raw_device())
            .cast_mut()
            .cast();
        Some(f(unsafe { metal::DeviceRef::from_ptr(ptr) }))
    }
}

#[cfg(target_vendor = "apple")]
mod apple;
#[cfg(target_vendor = "apple")]
pub use apple::MetalError;

/// Scoped native buffer access. The callback runs under wgpu's HAL guard.
/// Return from the callback before destroying, mapping or reentering wgpu.
pub struct Buffer<'a>(pub &'a wgpu::Buffer);

#[cfg(any(
    target_os = "linux",
    windows,
    target_os = "android",
    target_vendor = "apple"
))]
impl BorrowNative<ash::vk::Buffer> for Buffer<'_> {
    unsafe fn with_native<R>(&self, f: impl FnOnce(&ash::vk::Buffer) -> R) -> Option<R> {
        let guard = unsafe { self.0.as_hal::<wgpu::hal::vulkan::Api>()? };
        Some(f(&unsafe { guard.raw_handle() }))
    }
}

#[cfg(target_vendor = "apple")]
impl BorrowNative<metal::BufferRef> for Buffer<'_> {
    unsafe fn with_native<R>(&self, f: impl FnOnce(&metal::BufferRef) -> R) -> Option<R> {
        use foreign_types::ForeignTypeRef;
        let guard = unsafe { self.0.as_hal::<wgpu::hal::metal::Api>()? };
        // Both bindings refer to the same MTLBuffer, retained by the guard.
        let ptr = std::ptr::from_ref(guard.raw_handle()).cast_mut().cast();
        Some(f(unsafe { metal::BufferRef::from_ptr(ptr) }))
    }
}

#[cfg(windows)]
mod dx12;
