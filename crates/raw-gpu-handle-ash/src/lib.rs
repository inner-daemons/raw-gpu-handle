//! Vulkan interoperability profiles for ash.
#[cfg(any(windows, target_os = "linux"))]
mod external;
#[cfg(any(windows, target_os = "linux"))]
pub use external::*;

#[cfg(target_os = "linux")]
pub use raw_gpu_handle_ipc as ipc;
