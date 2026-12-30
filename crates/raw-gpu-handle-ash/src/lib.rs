//! Vulkan interoperability profiles for ash.
#[cfg(target_os = "linux")]
mod fd;
#[cfg(target_os = "linux")]
pub use fd::*;

#[cfg(target_os = "linux")]
pub mod ipc;
