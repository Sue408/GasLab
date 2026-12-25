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
    let use_fallback = std::env::var("GASLAB_TEST_ADAPTER")
        .map(|v| {
            matches!(
                v.to_ascii_lowercase().as_str(),
                "fallback" | "software" | "cpu"
            )
        })
        .unwrap_or(false);
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: if use_fallback {
            wgpu::PowerPreference::LowPower
        } else {
            wgpu::PowerPreference::HighPerformance
        },
        compatible_surface: None,
        force_fallback_adapter: use_fallback,
        ..Default::default()
    }))
    .expect("headless GPU adapter required for tests (set GASLAB_TEST_ADAPTER=fallback for software fallback)");

    let mut required_features = wgpu::Features::empty();
    if enable_f16 && adapter.features().contains(wgpu::Features::SHADER_F16) {
        required_features |= wgpu::Features::SHADER_F16;
    }
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gaslab-headless-test-device"),
        required_features,
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .expect("headless GPU device creation failed")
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

    let data = slice
        .get_mapped_range()
        .expect("failed to map test readback range");
    let out = bytemuck::cast_slice::<u8, T>(&data).to_vec();
    drop(data);
    staging.unmap();
    out
}
