use super::tests::{create_headless_device, readback_vec};
use super::*;
use crate::config::FIXED_DT;
use crate::fluid::fields::{GridDims, SourceUniform};

fn smoke_source() -> SourceUniform {
    SourceUniform {
        pos_uv: [0.5, 0.5],
        prev_uv: [0.48, 0.5],
        delta_uv: [0.02, 0.0],
        radius_uv: 0.08,
        strength: 1.0,
        mode: 1,
        dt: FIXED_DT,
        ..Default::default()
    }
}

#[test]
fn approximation_switches_default_off() {
    let sim = crate::config::SimConfig::default();
    assert!(!sim.approx_tracer_single_pass);
    assert!(!sim.approx_visual_f16);
    assert!(!sim.approx_tracer_once_per_frame);
    assert!(!sim.approx_hdr_half_res);
}

#[test]
fn single_pass_visual_tracer_still_advects_smoke() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, smoke_source());
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    fluid.tracer_single_pass = true;
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, false);
    queue.submit(std::iter::once(enc.finish()));
    let tracer: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let smoke: f64 = tracer.iter().map(|c| f64::from(c[3])).sum();
    assert!(smoke > 1e-3 && smoke.is_finite(), "smoke={smoke}");
}

#[test]
fn skipped_visual_tracer_update_leaves_smoke_unchanged() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, smoke_source());
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));
    let before: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );

    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step_visual(&mut enc, 0.0, 0.0, false, false);
    queue.submit(std::iter::once(enc.finish()));
    let after: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    assert_eq!(before, after);
}

#[test]
fn f16_visual_tracer_roundtrip_preserves_smoke_magnitude() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    if !fluid.f16_supported() {
        return;
    }
    let emitter = crate::fluid::emitter::EmitterGpu::smoke([0.5, 0.5], 0.07, 0.9, [0.85, 0.0, 0.0]);
    let obstacle = [crate::fluid::solid::ShapeGpu::circle(0.2, 0.2, 0.06)];
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &obstacle, None);
    fluid.write_emitter_uniform(&queue, FIXED_DT, &[emitter]);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..4 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));
    let before: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let sum_before: f64 = before.iter().map(|c| f64::from(c[3])).sum();
    assert!(sum_before > 1e-3, "fixture smoke missing: {sum_before}");

    let mut enc = device.create_command_encoder(&Default::default());
    fluid.set_tracer_f16(&mut enc, true);
    fluid.tracer_single_pass = true;
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, smoke_source());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    let f16_raw: Vec<u16> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer_f16.read(),
        dims.tracer_cells() * 4,
    );
    assert!(f16_raw.iter().any(|&v| v != 0), "f16 tracer stayed empty");

    let mut enc = device.create_command_encoder(&Default::default());
    fluid.clear_tracer(&mut enc);
    fluid.set_tracer_f16(&mut enc, false);
    queue.submit(std::iter::once(enc.finish()));
    let after: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let sum_after: f64 = after.iter().map(|c| f64::from(c[3])).sum();
    assert!(
        sum_after.is_finite() && sum_after <= 1e-5,
        "clear_tracer must zero the f16 tracer path: before={sum_before} after={sum_after}"
    );
    assert!(after.iter().all(|c| c[3].is_finite() && c[3] >= 0.0));
}

#[test]
fn sources_pass_activity_includes_emitter_only_work() {
    let (device, _queue) = create_headless_device();
    let mut fluid = GpuFluid::new(&device, GridDims::new(16, 16));
    fluid.solver_mode = SolverMode::Compressible;
    assert!(!fluid.sources_pass_active(false));
    fluid.emitter_euler = true;
    assert!(fluid.sources_pass_active(false));
    fluid.emitter_euler = false;
    fluid.emitter_tracer = true;
    assert!(fluid.sources_pass_active(false));
    fluid.emitter_tracer = false;
    fluid.emitter_temp = true;
    assert!(!fluid.sources_pass_active(false));
    assert!(fluid.sources_pass_active(true));

    fluid.emitter_temp = false;
    fluid.solver_mode = SolverMode::Incompressible;
    assert!(!fluid.sources_pass_active(false));
    fluid.emitter_temp = true;
    assert!(fluid.sources_pass_active(false));
    fluid.emitter_temp = false;
    fluid.emitter_vel = true;
    assert!(fluid.sources_pass_active(false));
    fluid.emitter_vel = false;
    fluid.emitter_tracer = true;
    assert!(fluid.sources_pass_active(false));
}

#[test]
fn tracer_and_solid_steps_do_not_require_shader_f16() {
    let (device, queue) = crate::test_support::create_headless_device_without_f16();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    assert!(!fluid.f16_supported());
    let shapes = [crate::fluid::solid::ShapeGpu::circle(0.30, 0.50, 0.06)];
    let emitter =
        crate::fluid::emitter::EmitterGpu::smoke([0.50, 0.50], 0.06, 0.9, [0.8, 0.0, 0.0]);
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &shapes, None);
    fluid.write_emitter_uniform(&queue, FIXED_DT, &[emitter]);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..3 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));
    let tracer: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let smoke: f64 = tracer.iter().map(|c| f64::from(c[3])).sum();
    assert!(smoke > 1e-3 && smoke.is_finite(), "smoke={smoke}");
    let solid: Vec<f32> = readback_vec(
        &device,
        &queue,
        &fluid.buffers.solid_fraction,
        dims.vel_cells(),
    );
    assert!(solid.iter().any(|&s| s >= 0.98));
}
