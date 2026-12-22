use super::*;
use crate::config::FIXED_DT;
use crate::fluid::fields::{GridDims, SimStats, SourceUniform, srgb_to_oklab};

fn create_headless_device() -> (wgpu::Device, wgpu::Queue) {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .expect("headless GPU adapter required for fluid tests");

    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gaslab-fluid-test-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .expect("headless GPU device creation failed")
}

fn readback_vec<T: bytemuck::Pod>(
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

#[test]
fn quiescent_gas_remains_still_and_divergence_free() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);

    let src = SourceUniform {
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };

    for _ in 0..10 {
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, src);
        let mut encoder = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut encoder, 0.0, false);
        queue.submit(std::iter::once(encoder.finish()));
    }

    let stats: Vec<SimStats> = readback_vec(&device, &queue, &fluid.buffers.stats, 1);
    let div: Vec<f32> = readback_vec(&device, &queue, &fluid.buffers.div, dims.vel_cells());
    let max_div = div.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));

    assert!(
        stats[0].max_speed.is_finite() && stats[0].max_speed < 1e-6,
        "quiescent gas moved: max_speed={}, max_div={}",
        stats[0].max_speed,
        max_div
    );
    assert!(
        max_div.is_finite() && max_div < 1e-6,
        "quiescent gas non-zero divergence: max_div={}",
        max_div
    );
}

#[test]
fn pressure_projection_reduces_divergence_below_threshold() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.rbgs_iters = 260;

    // Deterministic localized horizontal impulse in the center of the domain
    let src = SourceUniform {
        pos_uv: [0.52, 0.50],
        prev_uv: [0.48, 0.50],
        delta_uv: [0.04, 0.0],
        radius_uv: 0.08,
        strength: 0.8,
        mode: 3,
        dt: FIXED_DT,
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };

    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, src);
    let mut encoder = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut encoder, 0.0, true);
    queue.submit(std::iter::once(encoder.finish()));

    // Pre-projection divergence was stored in `div` during the step; recompute post-projection div
    // by running one zero-source divergence check from current (u, v) on CPU for exact ground truth.
    let pre_div: Vec<f32> = readback_vec(&device, &queue, &fluid.buffers.div, dims.vel_cells());
    let pre_max_div = pre_div.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));
    let pre_sum_div: f64 = pre_div.iter().map(|&x| f64::from(x)).sum();
    let p_vals: Vec<f32> = readback_vec(&device, &queue, &fluid.buffers.p, dims.vel_cells());
    let p_max = p_vals.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));

    let u: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.u.read(), dims.u_faces());
    let v: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.v.read(), dims.v_faces());
    let n = dims.vel_n as usize;
    let dx = dims.dx();

    let mut post_max_div = 0.0_f32;
    let mut post_l2 = 0.0_f64;
    let mut post_sum_div = 0.0_f64;
    let mut max_ij = (0usize, 0usize);
    for j in 0..n {
        for i in 0..n {
            let ul = u[j * (n + 1) + i];
            let ur = u[j * (n + 1) + i + 1];
            let vu = v[j * n + i];
            let vd = v[(j + 1) * n + i];
            let d = ((ur - ul) + (vd - vu)) / dx;
            assert!(d.is_finite(), "NaN/Inf divergence at ({i}, {j})");
            if d.abs() > post_max_div {
                post_max_div = d.abs();
                max_ij = (i, j);
            }
            post_l2 += f64::from(d) * f64::from(d);
            post_sum_div += f64::from(d);
        }
    }
    let post_rms_div = (post_l2 / dims.vel_cells() as f64).sqrt();

    assert!(
        pre_max_div > 1.0,
        "fixture impulse should create non-trivial initial divergence, got pre_max_div={pre_max_div}"
    );
    assert!(
        post_max_div < pre_max_div * 0.01 && post_rms_div < 1e-2,
        "pressure projection residual too high: pre_max_div={pre_max_div}, pre_sum_div={pre_sum_div}, p_max={p_max}, post_max_div={post_max_div} at {max_ij:?}, post_rms_div={post_rms_div}, post_sum_div={post_sum_div}"
    );
}

#[test]
fn passive_oklab_tracer_conserves_mass_and_signed_chroma_in_still_air() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 128); // Dual-resolution check (vel 64, tracer 128)
    let mut fluid = GpuFluid::new(&device, dims);

    let cyan_oklab = srgb_to_oklab([98.0 / 255.0, 234.0 / 255.0, 211.0 / 255.0]);
    let src = SourceUniform {
        pos_uv: [0.5, 0.5],
        prev_uv: [0.5, 0.5],
        delta_uv: [0.0, 0.0],
        radius_uv: 0.08,
        strength: 0.9,
        color_oklab: cyan_oklab,
        mode: 1,
        dt: FIXED_DT,
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };

    // Inject one puff with zero velocity impulse
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, src);
    let mut encoder = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut encoder, 0.0, true);
    queue.submit(std::iter::once(encoder.finish()));

    let initial: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let init_mass: f64 = initial.iter().map(|c| f64::from(c[3])).sum();
    assert!(
        init_mass > 1.0,
        "expected injected smoke mass > 1.0, got {init_mass}"
    );

    // Advance 8 quiescent steps (no source, zero velocity)
    let empty_src = SourceUniform {
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    for _ in 0..8 {
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, empty_src);
        let mut encoder = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut encoder, 0.0, false);
        queue.submit(std::iter::once(encoder.finish()));
    }

    let after: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let after_mass: f64 = after.iter().map(|c| f64::from(c[3])).sum();
    let min_a = after.iter().fold(0.0_f32, |acc, c| acc.min(c[1]));
    let rel_err = (after_mass - init_mass).abs() / init_mass;

    assert!(
        rel_err < 1e-4,
        "tracer mass drifted in still air: init_mass={init_mass}, after_mass={after_mass}, rel_err={rel_err}"
    );
    assert!(
        min_a < -0.01,
        "signed OKLab `a` channel was clipped (cyan lost negative chroma): min_a={min_a}"
    );
}
