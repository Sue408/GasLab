use crate::config::{FIXED_DT, SolverMode};
use crate::fluid::GpuFluid;
use crate::fluid::boundary::BoundaryConfig;
use crate::fluid::emitter::EmitterGpu;
use crate::fluid::fields::{GridDims, SourceUniform};

fn headless_gpu() -> (wgpu::Device, wgpu::Queue) {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .expect("headless GPU adapter must be available");
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gaslab-u4-test"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .expect("headless GPU device creation failed")
}

fn readback_f32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    count: usize,
) -> Vec<f32> {
    let bytes = (count * std::mem::size_of::<f32>()) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("u4-readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buf, 0, &staging, 0, bytes);
    queue.submit(std::iter::once(enc.finish()));
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    let data = slice.get_mapped_range().expect("map readback");
    let out = bytemuck::cast_slice::<u8, f32>(&data).to_vec();
    drop(data);
    staging.unmap();
    out
}

#[test]
fn implicit_viscosity_damps_velocity_cleanly_and_stays_stable() {
    let (device, queue) = headless_gpu();
    let dims = GridDims::new(64, 64);

    let run_peak_speed = |nu: f32| {
        let mut fluid = GpuFluid::new(&device, dims);
        fluid.viscosity = nu;
        let stir = SourceUniform {
            pos_uv: [0.5, 0.5],
            prev_uv: [0.46, 0.5],
            delta_uv: [0.04, 0.0],
            radius_uv: 0.12,
            strength: 1.4,
            mode: 3,
            dt: FIXED_DT,
            vel_n: dims.vel_n,
            tracer_n: dims.tracer_n,
            ..Default::default()
        };
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, stir);
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..5 {
            fluid.encode_step(&mut enc, 0.0, 0.0, true);
        }
        queue.submit(std::iter::once(enc.finish()));

        // Let the stirred vortex decay freely for 80 steps (~0.67 s)
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..80 {
            fluid.encode_step(&mut enc, 0.0, 0.0, false);
        }
        fluid.schedule_stats_copy(&mut enc);
        queue.submit(std::iter::once(enc.finish()));
        fluid.begin_stats_map();
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        fluid.poll_stats(&device);
        fluid.cached_stats().max_speed
    };

    let inviscid_peak = run_peak_speed(0.0);
    let viscous_peak = run_peak_speed(0.005);
    assert!(
        inviscid_peak.is_finite() && viscous_peak.is_finite(),
        "speeds must be finite: inviscid={inviscid_peak}, viscous={viscous_peak}"
    );
    assert!(
        viscous_peak < inviscid_peak * 0.72,
        "high viscosity must significantly damp kinetic energy (inviscid={inviscid_peak}, viscous={viscous_peak})"
    );
}

#[test]
fn implicit_viscosity_preserves_mirror_symmetry() {
    let (device, queue) = headless_gpu();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.viscosity = 0.0025;
    fluid.boundary = BoundaryConfig::open_top();
    let emitters = [EmitterGpu::fuel_jet(
        [0.5, 0.82],
        [0.0, -1.0],
        0.9,
        0.04,
        1.0,
    )];
    fluid.write_emitter_uniform(&queue, FIXED_DT, &emitters);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 1.0, 0.1, SourceUniform::default());

    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..35 {
        fluid.encode_step(&mut enc, 0.0, 1.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let v = readback_f32(&device, &queue, fluid.buffers.v.read(), dims.v_faces());
    let n = dims.vel_n as usize;
    let mut max_asym = 0.0_f32;
    for j in 0..=n {
        for i in 0..(n / 2) {
            let vl = v[j * n + i];
            let vr = v[j * n + (n - 1 - i)];
            max_asym = max_asym.max((vl - vr).abs());
        }
    }
    assert!(
        max_asym < 1e-4,
        "viscous symmetric plume should stay mirror symmetric, got max_asym={max_asym}"
    );
}

#[test]
fn live_cursor_probe_reports_local_velocity_and_mach() {
    let (device, queue) = headless_gpu();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.solver_mode = SolverMode::Compressible;
    fluid.boundary = BoundaryConfig::wind_tunnel(1.8);
    // Probe upstream of the rightward-propagating starting shock to sample the Ma 1.8 freestream.
    fluid.probe_uv = [0.08, 0.50];
    let idle = SourceUniform {
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    fluid.write_solid_uniform(&queue, FIXED_DT, 1e-4, &[], None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, idle);

    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..90 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    fluid.schedule_stats_copy(&mut enc);
    queue.submit(std::iter::once(enc.finish()));
    fluid.begin_stats_map();
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    fluid.poll_stats(&device);
    let st = fluid.cached_stats();
    assert!(st.probe_valid > 0.5, "probe inside domain must be valid");
    assert!(
        st.probe_aux2 > 0.5 && st.probe_u > 0.5,
        "supersonic probe should read active flow, got Ma={} u={}",
        st.probe_aux2,
        st.probe_u
    );
    // Verify probe cell values match direct GPU buffer readback at the exact probed cell.
    let n = dims.vel_n as usize;
    let pi = (0.08_f32 * n as f32).floor() as usize;
    let pj = (0.50_f32 * n as f32).floor() as usize;
    let u_all = readback_f32(&device, &queue, fluid.buffers.u.read(), dims.u_faces());
    let u_ref = 0.5 * (u_all[pj * (n + 1) + pi] + u_all[pj * (n + 1) + pi + 1]);
    assert!(
        (st.probe_u - u_ref).abs() < 1e-4,
        "probe_u ({}) must match exact cell readback ({u_ref})",
        st.probe_u
    );

    // Pointer outside domain must mark probe invalid
    fluid.probe_uv = [-1.0, -1.0];
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_reduce(&mut enc);
    fluid.schedule_stats_copy(&mut enc);
    queue.submit(std::iter::once(enc.finish()));
    fluid.begin_stats_map();
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    fluid.poll_stats(&device);
    assert!(
        fluid.cached_stats().probe_valid < 0.5,
        "probe outside domain must report invalid"
    );
}
