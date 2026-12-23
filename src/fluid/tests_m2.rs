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
