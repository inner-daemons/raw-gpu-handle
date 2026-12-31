//! Vulkan interoperability profiles for ash.
#[cfg(any(windows, target_os = "linux"))]
mod external;
#[cfg(any(windows, target_os = "linux"))]
pub use external::*;
