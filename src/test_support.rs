//! Shared headless GPU helper for tests and benchmark-support diagnostics.

pub(crate) fn report_skip(test: &str, reason: &str) {
    use std::io::Write;
    // Direct stderr write bypasses libtest's per-test capture so skip reports stay visible
    // in the default `cargo test` summary output.
    let line = format!("[skip] {test}: {reason}\n");
    let _ = std::io::stderr().write_all(line.as_bytes());
}

pub(crate) fn create_headless_device() -> (wgpu::Device, wgpu::Queue) {
    create_headless_device_with_f16(true)
}

/// Device with adapter features left disabled, for non-f16 fallback-path tests.
pub(crate) fn create_headless_device_without_f16() -> (wgpu::Device, wgpu::Queue) {
    create_headless_device_with_f16(false)
}

fn create_headless_device_with_f16(enable_f16: bool) -> (wgpu::Device, wgpu::Queue) {
    let (device, queue, _, _) = crate::gpu::adapter::create_headless_device(
        "gaslab-headless-test-device",
        enable_f16,
        false,
    )
    .expect("headless GPU adapter required for tests (set GASLAB_TEST_ADAPTER=fallback for software fallback)");
    (device, queue)
}

pub(crate) fn readback_vec<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    count: usize,
) -> Vec<T> {
    let byte_len = (count * std::mem::size_of::<T>()) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-readback-staging"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("test-readback-encoder"),
    });
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, byte_len);
    queue.submit(std::iter::once(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        tx.send(res).expect("channel send failed");
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv()
        .expect("readback channel closed")
        .expect("buffer map failed");

    let data = slice.get_mapped_range().expect("readback mapped range");
    let out: Vec<T> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    staging.unmap();
    out
}
