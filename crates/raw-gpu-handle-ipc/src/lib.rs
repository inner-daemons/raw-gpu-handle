//! GPU resource transfers between trusted peers.
//! The wire format is RGH1, device and driver UUIDs, then little-endian
//! allocation size (u64), memory type (u32) and buffer length (u64).
//! RGH2 uses the same fields for GPU storage buffers released to EXTERNAL.
//! RGI1 replaces length with width and height (u32 each). RGI2 adds SAMPLED usage. RGS1 uses
//! the UUIDs followed by a kind byte (0 binary, 1 timeline), 11 reserved zero bytes
//! and a little-endian u64 wait value. Binary wait values must be zero.
//! Metadata decoding never establishes handle provenance or synchronization.
#![cfg(any(unix, windows))]
use raw_gpu_handle::{
    Buffer, DeviceId, Region, Semaphore,
    vulkan::{Dedicated, Rgba8Image},
};
use std::io;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub use linux::*;

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid GPU handle datagram")
}

fn header(tag: &[u8; 4], id: DeviceId) -> [u8; 56] {
    let mut bytes = [0; 56];
    bytes[..4].copy_from_slice(tag);
    bytes[4..20].copy_from_slice(&id.device_uuid);
    bytes[20..36].copy_from_slice(&id.driver_uuid);
    bytes
}

fn memory_header(tag: &[u8; 4], memory: Dedicated) -> io::Result<[u8; 56]> {
    if memory.allocation_size == 0 || memory.memory_type >= 32 {
        return Err(invalid());
    }
    let mut bytes = header(tag, memory.id);
    bytes[36..44].copy_from_slice(&memory.allocation_size.to_le_bytes());
    bytes[44..48].copy_from_slice(&memory.memory_type.to_le_bytes());
    Ok(bytes)
}

fn id(bytes: &[u8; 56]) -> DeviceId {
    DeviceId {
        device_uuid: bytes[4..20].try_into().unwrap(),
        driver_uuid: bytes[20..36].try_into().unwrap(),
    }
}
fn decode_memory(bytes: &[u8; 56], id: DeviceId) -> io::Result<Dedicated> {
    let allocation_size = u64::from_le_bytes(bytes[36..44].try_into().unwrap());
    let memory_type = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
    if allocation_size == 0 || memory_type >= 32 {
        return Err(invalid());
    }
    Ok(Dedicated {
        id,
        allocation_size,
        memory_type,
    })
}

/// Versioned, fixed-size metadata. Third-party transports can move the native
/// handle separately. Decoders reject other profiles and reserved bits.
pub trait Wire: Sized {
    fn encode(&self) -> io::Result<[u8; 56]>;
    fn decode(bytes: &[u8; 56]) -> io::Result<Self>;
}

impl Wire for Buffer<Dedicated> {
    fn encode(&self) -> io::Result<[u8; 56]> {
        let d = self;
        if d.region.offset() != 0 {
            return Err(invalid());
        }
        let mut bytes = memory_header(b"RGH1", d.memory)?;
        bytes[48..].copy_from_slice(&d.region.length().to_le_bytes());
        if !d.region.length().is_multiple_of(4) || d.region.length() > d.memory.allocation_size {
            return Err(invalid());
        }

        Ok(bytes)
    }
    fn decode(bytes: &[u8; 56]) -> io::Result<Self> {
        if &bytes[..4] != b"RGH1" {
            return Err(invalid());
        }
        let memory = decode_memory(bytes, id(bytes))?;
        let length = u64::from_le_bytes(bytes[48..].try_into().unwrap());
        if !length.is_multiple_of(4) {
            return Err(invalid());
        }
        let region = Region::new(0, length, memory.allocation_size, 1).ok_or_else(invalid)?;
        Ok(Self { memory, region })
    }
}
impl Wire for Rgba8Image {
    fn encode(&self) -> io::Result<[u8; 56]> {
        let d = self;
        if d.width == 0 || d.height == 0 {
            return Err(invalid());
        }
        let mut bytes = memory_header(if d.sampled { b"RGI2" } else { b"RGI1" }, d.memory)?;
        bytes[48..52].copy_from_slice(&d.width.to_le_bytes());
        bytes[52..].copy_from_slice(&d.height.to_le_bytes());
        Ok(bytes)
    }
    fn decode(bytes: &[u8; 56]) -> io::Result<Self> {
        let sampled = match &bytes[..4] {
            b"RGI1" => false,
            b"RGI2" => true,
            _ => return Err(invalid()),
        };
        let memory = decode_memory(bytes, id(bytes))?;
        let width = u32::from_le_bytes(bytes[48..52].try_into().unwrap());
        let height = u32::from_le_bytes(bytes[52..].try_into().unwrap());
        if width == 0 || height == 0 {
            return Err(invalid());
        }
        Ok(Self {
            memory,
            width,
            height,
            sampled,
        })
    }
}
impl Wire for (DeviceId, Semaphore) {
    fn encode(&self) -> io::Result<[u8; 56]> {
        let mut bytes = header(b"RGS1", self.0);
        if let Semaphore::Timeline(value) = self.1 {
            bytes[36] = 1;
            bytes[48..].copy_from_slice(&value.to_le_bytes());
        }
        Ok(bytes)
    }
    fn decode(bytes: &[u8; 56]) -> io::Result<Self> {
        if &bytes[..4] != b"RGS1" || bytes[37..48] != [0; 11] {
            return Err(invalid());
        }
        let value = u64::from_le_bytes(bytes[48..].try_into().unwrap());
        let kind = match bytes[36] {
            0 if value == 0 => Semaphore::Binary,
            1 => Semaphore::Timeline(value),
            _ => return Err(invalid()),
        };
        Ok((id(bytes), kind))
    }
}

impl Wire for raw_gpu_handle::vulkan::Storage {
    fn encode(&self) -> io::Result<[u8; 56]> {
        let mut bytes = self.0.encode()?;
        bytes[..4].copy_from_slice(b"RGH2");
        Ok(bytes)
    }
    fn decode(bytes: &[u8; 56]) -> io::Result<Self> {
        if &bytes[..4] != b"RGH2" {
            return Err(invalid());
        }
        let mut frame = *bytes;
        frame[..4].copy_from_slice(b"RGH1");
        Ok(Self(Buffer::decode(&frame)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const ID: DeviceId = DeviceId {
        device_uuid: [7; 16],
        driver_uuid: [8; 16],
    };
    const MEMORY: Dedicated = Dedicated {
        id: ID,
        allocation_size: 8192,
        memory_type: 3,
    };

    #[test]
    fn compatible_buffer_encoding() {
        let d = Buffer {
            memory: MEMORY,
            region: Region::new(0, 68, 8192, 4).unwrap(),
        };
        let mut bytes = d.encode().unwrap();
        assert_eq!(&bytes[..4], b"RGH1");
        assert_eq!(&bytes[36..44], &8192u64.to_le_bytes());
        assert_eq!(Buffer::decode(&bytes).unwrap(), d);
        let storage = raw_gpu_handle::vulkan::Storage(d.clone());
        assert!(Buffer::decode(&storage.encode().unwrap()).is_err());
        assert!(raw_gpu_handle::vulkan::Storage::decode(&bytes).is_err());
        bytes[44] = 32;
        assert!(Buffer::decode(&bytes).is_err());
        bytes[44] = 3;
        bytes[55] = 1;
        assert!(Buffer::decode(&bytes).is_err());
    }

    #[test]
    fn image_usage_and_dimensions_survive_framing() {
        for sampled in [false, true] {
            let d = Rgba8Image {
                memory: MEMORY,
                width: 17,
                height: 9,
                sampled,
            };
            let mut bytes = d.encode().unwrap();
            assert_eq!(Rgba8Image::decode(&bytes).unwrap(), d);
            assert!(Buffer::decode(&bytes).is_err());
            bytes[48..52].fill(0);
            assert!(Rgba8Image::decode(&bytes).is_err());
        }
    }

    #[test]
    fn reject_ambiguous_semaphores() {
        for pos in [0, 36, 37, 47, 48, 55] {
            let mut bytes = (ID, Semaphore::Binary).encode().unwrap();
            bytes[pos] = 2;
            assert!(<(DeviceId, Semaphore)>::decode(&bytes).is_err());
        }
    }
}

#[cfg(windows)]
pub mod win32;
