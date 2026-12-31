# raw-gpu-handle

A Rust experiment in sharing GPU resources between libraries that do not depend
on each other. The core crate has no dependencies. Two libraries can agree on
a descriptor, a transport and a set of ownership rules, then implement their
sides independently. The API is experimental.

## Try it

Use Rust 1.88 or later. The workspace pins wgpu 31.0.1 because the
adapters use its native HAL interfaces.

```sh
cargo run --locked -p demo
```

**Linux** needs Vulkan 1.1+, VK_KHR_external_memory_fd, opaque FD export and
import for transfer-source buffers, and a compatible host-visible coherent
memory type. Mesa lavapipe works. The demo writes a byte pattern with ash,
exports a dedicated allocation, drops the producer, imports the FD on the
same device and copies through wgpu into a separate readback buffer. It checks
all bytes for three sizes. The transfer needs no external semaphore because
the producer completes its host writes before the first GPU submission.

**Windows** runs the same Vulkan buffer demo with VK_KHR_external_memory_win32
and OPAQUE_WIN32. This uses owned NT handles, which the application closes
after import. Run `cargo run --locked -p demo -- --ipc` to receive
buffers from a trusted child over private pipes. Only NT handles are supported.
The `raw_gpu_handle_ipc::win32` module pairs 56 bytes of metadata with an
8-byte source handle value. The receiver calls `receive` with an existing
process handle that grants PROCESS_DUP_HANDLE. It must acknowledge duplication
before the sender drops the source. Never accept offers from unknown peers
or use the transmitted number as a local handle.

**macOS** uses wgpu's Metal backend. The demo creates a 37 × 19 RGBA8 texture
and a buffer in shared Metal storage, moves both objects into wgpu and checks
the bytes after GPU readback. The import itself reuses native storage.

Use `Import<(), metal::Texture>` or `Import<(), metal::Buffer>` on
`raw_gpu_handle_wgpu::Device`. The native object describes itself, so the
descriptor is `()`. The resource must be fully initialized, idle, exclusively
owned and created on the same Metal device. Never retain a CPU pointer, view
or heap alias for concurrent use. Texture imports accept single-level,
single-sample shader-readable RGBA8Unorm 2D textures. This is local ownership
transfer within one process.

## Choose a contract

| Purpose | Core API | Implemented adapters |
| --- | --- | --- |
| Use an object while the owner holds a guard | `BorrowNative<T>` | Vulkan and D3D12 devices, queues, buffers and textures, Metal devices, buffers and textures |
| Transfer an initialized buffer | `Export`, `Import`, `vulkan::Transfer` | Linux and Windows ash export/import and wgpu Vulkan import |
| Transfer an optimal RGBA8 image | `vulkan::ImageTransfer` | ash export/import, wgpu snapshot export and zero-copy import on Linux and Windows |
| Exchange synchronization payloads | `vulkan::SemaphoreTransfer` | ash binary and timeline semaphores |
| Describe additional resources | `Texture`, `Plane` | Metadata only |

A borrowed handle stays local. Never destroy it, retain it beyond the callback,
or change resource state behind the owner's back. Avoid reentering wgpu while
a guard is held. Externally synchronize queue use. A native device or queue
handle cannot be sent to a different process by copying its address.

For owned exchange, see the [Linux example](demo/src/main.rs) and
[ash implementation](crates/raw-gpu-handle-ash/src/external.rs). The central handoff is

```rust,ignore
use raw_gpu_handle::{Export, Import};
let bridge = raw_gpu_handle_wgpu::Device(&device);
let transfer = bridge.with_ash(|ash| ash.upload(&bytes)?.export())??;
// The producer has released its objects, with no pending GPU work or aliases.
let source = unsafe { bridge.import(transfer)? };
```

### Implement another backend

Wrap a local producer or device and implement the core traits for a shared
`External<Descriptor, Handle>` type. The [core crate](crates/raw-gpu-handle/src/lib.rs)
defines Vulkan profiles without linking Vulkan. An implementation targeting
the host-upload buffer profile (RGH1) must agree on all of the following.

1. Use a dedicated Vulkan OPAQUE_FD or OPAQUE_WIN32 allocation bound at offset zero to an
   exclusive TRANSFER_SRC buffer with no creation flags. The logical byte
   length is nonzero and divisible by four. Preserve the allocation size,
   memory type index, device UUID and driver UUID.
2. Finish initialization of the entire logical range. Use the host-only
   producer protocol above. Give the importer exclusive ownership. A resource
   with pending device writes needs a separate synchronization protocol.
3. Recheck capability, identity and memory requirements. The FD stays owned
   by Rust on failure until Vulkan accepts it in a successful memory allocation.
   Then Vulkan owns it, even if a later bind fails. A wgpu import is COPY_SRC
   only and cannot be mapped.
4. Treat import as unsafe. Matching metadata cannot prove provenance,
   initialization or absence of aliases. Only accept trusted producers.

For a new profile, define a distinct owned handle type and specify the format,
layout, allowed uses, lifetime and synchronization rules. A dma-buf and a
Vulkan opaque FD have different contracts even though both use file descriptors.
For IPC, transfer a real OS handle (for example via SCM_RIGHTS), authenticate
the peer and version the metadata separately. On Linux, `raw_gpu_handle_ipc` (also re-exported as `raw_gpu_handle_ash::ipc`) sends
one descriptor and one FD per Unix datagram. Use `send` / `receive` for
buffers (RGH1), `send_image` / `receive_image` for images (RGI1 transfer-only, RGI2 sampleable), and
`send_semaphore` / `receive_semaphore` for semaphore references (RGS1).
For a resource paired with a semaphore, use `send_with_semaphore` and
`receive_with_semaphore`. The two 56-byte frames and two FDs travel in one
datagram, in resource-then-semaphore order. Check that the descriptors
identify the expected device and driver. Pairing is atomic on the socket,
but the caller still owns synchronization and resource state transitions.

Each receiver rejects mismatched types. Sending consumes the handle even if
the socket operation fails. The transport does not submit waits or signals. Run
`cargo run --locked -p demo -- --ipc` to transfer three buffers from a trusted
child that exits before the parent imports them. Never import untrusted input. Concurrent access to one allocation requires a separate protocol.

## Selecting a receiver

For a Vulkan transfer, read the source `DeviceId` from its descriptor before
opening the receiver. Pass the enumerated wgpu adapters and that identity to
`raw_gpu_handle_wgpu::matching_adapter`. It compares both device UUID and
driver UUID and returns `NoMatchingAdapter` if either differs. Use `open` or
`open_with_semaphores` on the returned adapter, passing a
`wgpu::DeviceDescriptor` with the features, limits and memory hints you
need. The ash equivalent for
enumeration is `physical_device_id`. Matching identifies a candidate, while
the importer checks allocation compatibility. Neither check authenticates
an IPC peer.

## Lifetime and error handling

- Keep the Vulkan instance, device and queue alive for the entire operation.
  Serialize native and wgpu access to the same queue, including callbacks.
  Finish all uses before dropping an ash allocation. Calling `into_raw`
  transfers the duty to destroy the buffer or image before freeing its memory.
- A failed import consumes the transfer. On Linux, Vulkan takes the FD on
  successful import and Rust closes it on failure. On Windows, Rust closes
  the local NT handle in either case. Obtain a fresh transfer before retrying.
- Native snapshot and acquisition submissions retain their command pool,
  fence and resources until completion or device loss. If waiting on the
  fence fails, the helper waits for the queue to become idle. Persistent
  driver errors can block this recovery. The helper reports the original
  failure even when a later wait succeeds. Treat device loss as terminal.
- A panic during queue submission can leave completion uncertain. Keep
  borrowed semaphores and their resources alive until the queue is known
  to be idle. Never resubmit the same binary wait on a guess.

## Storage buffers

Use `unsafe { bridge.export_buffer(&queue, &source)? }` to snapshot a fully
initialized wgpu COPY_SRC buffer, then `unsafe { bridge.import(transfer)? }`
to acquire that allocation as a writable STORAGE | COPY_SRC | COPY_DST buffer.
Serialize access to the queue. The original can be reused after export.
For several buffers, use `bridge.export_buffers(&queue, &[&a, &b])` and
`bridge.import_buffers(transfers)` under the same safety rules. Both methods
preserve input order and use a single native fence wait per nonempty batch.
All imports are consumed on failure. Keep the sources live and prevent
explicit destruction or mapping until export returns.

For native producers, `create_storage` creates an uninitialized allocation.
Complete the writes and release queue ownership to EXTERNAL before export.
A native importer must acquire ownership before use.

This GPU-written profile uses `vulkan::StorageTransfer` (RGH2). Use
`send_typed` and `receive_typed::<raw_gpu_handle::vulkan::Storage>` on Linux.
RGH1 is still the host-initialized, transfer-source-only profile. The two
types cannot be substituted. The compute test in [image.rs](crates/raw-gpu-handle-wgpu/tests/image.rs)
loads an imported texture and updates an imported storage buffer in WGSL.

## External images

If the producer already owns a wgpu texture, call
`unsafe { raw_gpu_handle_wgpu::Device(&device).export_texture(&queue, &texture)? }`.
The source must be fully initialized RGBA8Unorm with COPY_SRC, one layer,
one mip level and one sample. The call makes a GPU snapshot in exportable
memory, waits for completion and returns an RGI2 transfer. The original can
then be changed or destroyed without changing the snapshot. Serialize all
queue access during this operation.

The [image transfer test](crates/raw-gpu-handle-wgpu/tests/image.rs) uses ash
on a wgpu Vulkan device. The profile covers optimal RGBA8_UNORM 2D textures
with one level, layer and sample, and transfer source and destination usage.
Initialize the full image and release queue ownership to EXTERNAL in GENERAL
layout. Complete the submission before exporting. Import on a matching device
and acquire from EXTERNAL before reading. The test verifies every pixel after
destroying the source.

For zero-copy access use `Device::create_sampled_image` on the ash producer
and `unsafe { raw_gpu_handle_wgpu::Device(&device).import(transfer)? }` with
the core `Import` trait in scope. This acquires the image from EXTERNAL,
transitions to TRANSFER_SRC_OPTIMAL and supplies wgpu's initial state and
content validity. wgpu then owns the same VkImage and its dedicated memory.
If you have already imported it into ash on that device, use `acquire_image`.
These operations wait on a fence for the acquisition submission. Exclude all other queue
access while importing. No CPU readback or pixel copy is involved.

`create_image` retains the original transfer-only usage. Importing it directly
provides COPY_SRC and COPY_DST. If you also need TEXTURE_BINDING, use
`unsafe { raw_gpu_handle_wgpu::Device(&device).copy_external_image(&queue, transfer)? }`
to obtain a separate sampleable texture through a GPU copy. Both paths consume
the transfer. Use the queue belonging to the importing device.

## Checks

Run `./scripts/check.sh` for formatting, lint, docs and portable tests.
Pass installed target triples as arguments to cross-check the adapters.
For native Metal readback run `RGH_METAL=1 ./scripts/check.sh` on macOS.
For Linux memory and image tests set `RGH_VULKAN=1` and select the desired
Vulkan driver via `VK_DRIVER_FILES`. Optionally set `RGH_BINARY_ICD` and
`RGH_TIMELINE_ICD` to driver manifest paths. Each requests a mandatory
signal/wait round trip on the specified driver. For example, this lets
lavapipe run the external memory tests and SwiftShader run binary semaphores
on a machine without a discrete GPU.
Set `RGH_QUEUE_TIMELINE_ICD` to a driver manifest to check local wgpu queue
waits and signals on one timeline without requiring external semaphore support.

Individual checks

```sh
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
# On a Vulkan implementation without external semaphore support
RGH_VULKAN=1 ./scripts/check.sh
# Read pixels in wgpu after the Vulkan producer process exits
cargo test --locked -p raw-gpu-handle-wgpu --test image child_image_to_wgpu -- --ignored
cargo test --locked -p raw-gpu-handle-wgpu --test image child_wgpu_snapshot -- --ignored
```

### Release verification

Run `./scripts/package.sh` from a clean checkout with current stable Cargo,
Python 3 and registry access. It builds the four library archives together
using a temporary registry and checks the licenses and README in each.
The demo stays private. The dependency order is core, IPC, ash, then wgpu.

The Linux software checks exercise Mesa lavapipe for memory and images
and SwiftShader for binary semaphore exchange. For physical hardware,
select the vendor driver and repeat the checks below. Record the OS,
GPU, driver version and exact command with any failure.

| Runtime | Command | Expected result |
| --- | --- | --- |
| Linux or Windows Vulkan | `cargo run --locked -p demo -- --ipc` | Verify 4, 68 and 4096 bytes from a child process |
| Linux or Windows Vulkan | `cargo test --locked -p raw-gpu-handle-wgpu --test image -- --ignored` | Compare GPU readback with source bytes, including Linux child snapshots where available |
| macOS Metal | `cargo run --locked -p demo` | Verify both a 37 × 19 texture and a shared buffer |
| Vulkan with external timelines | Run the mandatory timeline test under External synchronization | Export, import, signal and wait for a timeline value |

Hardware-specific results are separate from CI compilation. Native Metal
import, Windows handle duplication, physical GPUs and external timeline
exchange still need hardware verification. A successful local timeline
test alone establishes no external handle support. The first release
covers dedicated allocations and the profiles above. Multi-plane video,
arbitrary suballocations and cross-process Metal sharing have no adapter.

## External synchronization

For one binary handoff, open both devices with `open_with_semaphores`.
Call `producer.signal_binary(&tx, commands)` to submit work and obtain a
transfer and a completion guard. Pass the transfer once to
`consumer.wait_binary(&rx, commands, transfer)`. Both calls are unsafe.
Serialize queue access, use the matching device on each side and arrange
any necessary queue ownership or image layout transitions.

Keep both guards alive to avoid a host wait between submissions. Call
`finish()` to observe completion errors. Dropping a guard waits for its
submission and can run wgpu callbacks, so avoid dropping inside a callback
or under a HAL lock. The [two-device test](crates/raw-gpu-handle-wgpu/tests/queue.rs)
shows a handoff between independent Vulkan devices on one adapter.

`raw_gpu_handle_wgpu::Queue(&queue).submit_synced(commands, waits, signals)`
attaches Vulkan semaphore points to a wgpu submission. This unsafe call
returns a submission index without waiting for the GPU. Each point names a
live Vulkan semaphore and a binary payload or timeline value. Waits gate the
whole submission. Serialize access to the queue and keep the semaphores alive
until their submissions complete. Do not mix pending HAL registrations with
this helper. See the [signal and wait test](crates/raw-gpu-handle-wgpu/tests/queue.rs).

Queue synchronization does not perform layout or queue-family transfers.
The existing snapshot and acquisition helpers still wait for completion.


For Vulkan, request `raw_gpu_handle_wgpu::open_with_semaphores` or enable
`raw_gpu_handle_ash::SEMAPHORE_EXTENSION` on your own device. Check external
semaphore properties for the intended type and create the source with
`VkExportSemaphoreCreateInfo` and `SEMAPHORE_KIND`. Use `Device::export_semaphore`
and `Device::import_semaphore` with a fresh matching destination. The import
is permanent. Binary and timeline payloads are supported at the ash API
boundary. Timeline use requires the corresponding device feature. The caller
must submit waits and signals and handle ownership and layout transitions.

Query `Device::semaphore_capabilities` separately for binary and timeline
payloads. A device may support local timeline operations while exposing only
binary external handles. The adapters check the appropriate direction before
calling the native import or export function.

The semaphore tests report missing capabilities with `--nocapture`. To require
an actual signal and wait, run the following separately on a Vulkan 1.2 driver
with the matching opaque handle capability. These commands fail on unsupported
drivers.

```sh
RGH_REQUIRE_SEMAPHORE=1 cargo test -p raw-gpu-handle-ash --test semaphore binary_payload -- --ignored
RGH_REQUIRE_SEMAPHORE=1 cargo test -p raw-gpu-handle-ash --test semaphore timeline_payload -- --ignored
```

## Integrating a transport

`raw-gpu-handle-ipc` has no graphics API dependencies. Its `Wire` trait encodes
and decodes the 56-byte metadata for each profile. Applications can use their
own authenticated channel to transport those bytes and the corresponding OS
handle together. Do not copy raw file descriptor numbers between processes.
The decoder checks framing and dimensions. It cannot verify handle provenance,
device compatibility, or completion of GPU work.

## License

Licensed under either of

* Apache License, Version 2.0
  ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
* MIT license
  ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.

## Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
