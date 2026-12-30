//! Device and driver identification for validating cross-API GPU compatibility.

/// Identifies the physical GPU and driver that owns a shared resource.
///
/// Cross-API GPU handles are only valid when imported onto the same physical
/// device (and, for driver-opaque handles such as `OPAQUE_FD` or
/// `OPAQUE_WIN32`, the same driver).
///
/// # Mapping to Graphics / Compute APIs
///
/// | Field | Vulkan (`VkPhysicalDeviceIDProperties`) | Direct3D 12 / DXGI | CUDA (`cudaDeviceProp`) |
/// |---|---|---|---|
/// | [`device_uuid`](Self::device_uuid) | `deviceUUID` | — | `uuid` |
/// | [`driver_uuid`](Self::driver_uuid) | `driverUUID` | — | — |
/// | [`luid`](Self::luid) | `deviceLUID` (when `deviceLUIDValid`) | `DXGI_ADAPTER_DESC1::AdapterLuid` | `luid` |
/// | [`node_mask`](Self::node_mask) | `deviceNodeMask` | `ID3D12Device::GetNodeCount` / node bit | `luidDeviceNodeMask` |
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DeviceId {
    /// 16-byte hardware device UUID (Vulkan `deviceUUID`, CUDA `uuid`).
    pub device_uuid: Option<[u8; 16]>,
    /// 16-byte driver build/implementation UUID (Vulkan `driverUUID`).
    ///
    /// Required to match when sharing driver-opaque handles (`OpaqueFd`,
    /// `Win32OpaqueNt`, `Win32OpaqueKmt`). Not required for cross-API formats
    /// like `DmaBufFd` or `D3D12ResourceNt`.
    pub driver_uuid: Option<[u8; 16]>,
    /// 8-byte locally unique adapter identifier (Windows `LUID` in little-endian
    /// `[LowPart, HighPart]` byte layout).
    pub luid: Option<[u8; 8]>,
    /// Bitmask selecting the physical device node within a linked multi-GPU
    /// adapter on Windows (typically `Some(1)` for single-GPU adapters).
    pub node_mask: Option<u32>,
}

impl DeviceId {
    /// Creates an empty `DeviceId` with all fields set to `None`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            device_uuid: None,
            driver_uuid: None,
            luid: None,
            node_mask: None,
        }
    }

    /// Creates a `DeviceId` from Vulkan's `deviceUUID` and `driverUUID`.
    #[inline]
    pub const fn from_vulkan_uuids(device_uuid: [u8; 16], driver_uuid: [u8; 16]) -> Self {
        Self {
            device_uuid: Some(device_uuid),
            driver_uuid: Some(driver_uuid),
            luid: None,
            node_mask: None,
        }
    }

    /// Creates a `DeviceId` from a Windows `LUID` (`low_part`, `high_part`) and node mask.
    #[inline]
    pub const fn from_luid(low_part: u32, high_part: i32, node_mask: u32) -> Self {
        let lo = low_part.to_le_bytes();
        let hi = high_part.to_le_bytes();
        Self {
            device_uuid: None,
            driver_uuid: None,
            luid: Some([lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]),
            node_mask: Some(node_mask),
        }
    }

    /// Attaches a Windows `LUID` and node mask to an existing `DeviceId`.
    #[inline]
    pub const fn with_luid(mut self, luid: [u8; 8], node_mask: u32) -> Self {
        self.luid = Some(luid);
        self.node_mask = Some(node_mask);
        self
    }

    /// Returns `true` if both IDs refer to the same physical GPU.
    ///
    /// Checks `luid` (and `node_mask` when both are set) if both sides provide
    /// a LUID, or `device_uuid` if both sides provide a device UUID. Returns
    /// `false` if there is no overlapping identifier or if any shared
    /// identifier disagrees.
    pub fn is_same_device(&self, other: &Self) -> bool {
        let mut matched_any = false;

        if let (Some(a), Some(b)) = (self.luid, other.luid) {
            if a != b {
                return false;
            }
            if let (Some(na), Some(nb)) = (self.node_mask, other.node_mask)
                && (na & nb) == 0
            {
                return false;
            }
            matched_any = true;
        }

        if let (Some(a), Some(b)) = (self.device_uuid, other.device_uuid) {
            if a != b {
                return false;
            }
            matched_any = true;
        }

        matched_any
    }

    /// Returns `true` if both IDs refer to the same physical GPU **and** the
    /// same driver build (required for driver-opaque handles such as
    /// `OpaqueFd` and `Win32OpaqueNt`).
    ///
    /// If either side lacks a `driver_uuid` (for example, CUDA or D3D12
    /// importing/exporting a handle), falls back to [`Self::is_same_device`].
    pub fn is_same_driver(&self, other: &Self) -> bool {
        if !self.is_same_device(other) {
            return false;
        }
        if let (Some(a), Some(b)) = (self.driver_uuid, other.driver_uuid) {
            return a == b;
        }
        true
    }
}
