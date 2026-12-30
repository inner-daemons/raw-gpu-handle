//! Scoped D3D12 COM references. Do not retain a clone past the callback.
use super::{Buffer, Device, Texture};
use raw_gpu_handle::BorrowNative;
use wgpu::hal::dx12::Api;
use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12Device, ID3D12Resource};

impl BorrowNative<ID3D12Device> for Device<'_> {
    unsafe fn with_native<R>(&self, f: impl FnOnce(&ID3D12Device) -> R) -> Option<R> {
        let guard = unsafe { self.0.as_hal::<Api>()? };
        Some(f(guard.raw_device()))
    }
}

impl BorrowNative<ID3D12CommandQueue> for Device<'_> {
    unsafe fn with_native<R>(&self, f: impl FnOnce(&ID3D12CommandQueue) -> R) -> Option<R> {
        let guard = unsafe { self.0.as_hal::<Api>()? };
        Some(f(guard.raw_queue()))
    }
}

impl BorrowNative<ID3D12Resource> for Texture<'_> {
    unsafe fn with_native<R>(&self, f: impl FnOnce(&ID3D12Resource) -> R) -> Option<R> {
        let guard = unsafe { self.0.as_hal::<Api>()? };
        Some(f(unsafe { guard.raw_resource() }))
    }
}

impl BorrowNative<ID3D12Resource> for Buffer<'_> {
    unsafe fn with_native<R>(&self, f: impl FnOnce(&ID3D12Resource) -> R) -> Option<R> {
        let guard = unsafe { self.0.as_hal::<Api>()? };
        Some(f(unsafe { guard.raw_resource() }))
    }
}
