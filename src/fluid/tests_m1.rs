use super::boundary::BoundaryConfig;
use super::tests::{create_headless_device, readback_vec};
use super::*;
use crate::config::{FIXED_DT, SolverMode};
use crate::fluid::fields::{GridDims, SourceUniform};
use crate::fluid::solid::ShapeGpu;
use crate::scene::SceneObjects;

#[test]
fn compressible_step_time_is_shared_outer_time() {
    let (device, _queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.solver_mode = SolverMode::Compressible;
    let (substeps, dt_sub) = fluid.compressible_schedule().expect("schedule");
    assert!((fluid.step_dt() - substeps as f32 * dt_sub).abs() < 1e-7);
    fluid.solver_mode = SolverMode::Incompressible;
    assert!((fluid.step_dt() - FIXED_DT).abs() < 1e-7);
}

#[test]
fn thermal_diffusion_conserves_heat_in_still_air() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    let idle = SourceUniform::default();
    let heat = SourceUniform {
        pos_uv: [0.5, 0.5],
        prev_uv: [0.5, 0.5],
        radius_uv: 0.10,
        strength: 0.65,
        mode: 4,
        dt: FIXED_DT * 4.0,
        ..Default::default()
    };
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, heat);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    let before: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    );
    let sum_before: f64 = before.iter().map(|t| f64::from(t[0])).sum();

    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, idle);
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..8 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));
    let after: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    );
    let sum_after: f64 = after.iter().map(|t| f64::from(t[0])).sum();
    assert!(
        (sum_after - sum_before).abs() / sum_before.abs().max(1e-9) < 2e-3,
        "conservative diffusion changed heat: before={sum_before}, after={sum_after}"
    );
}

#[test]
fn supersonic_mach_inflow_generates_no_fake_soot_or_burn_rate() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.solver_mode = SolverMode::Compressible;
    fluid.boundary = BoundaryConfig::wind_tunnel_mach(2.0);
    fluid.write_boundary_uniform(&queue, None, None);
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..12 {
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
    assert!(
        smoke < 1e-6,
        "supersonic Mach flow must not invent soot: {smoke}"
    );
}

#[test]
fn boundary_hover_and_selection_survive_step_uniform_write() {
    use crate::fluid::boundary::{BoundaryEdge, BoundaryKind, BoundaryUniform};
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let fluid = GpuFluid::new(&device, dims);
    let mut bc = BoundaryConfig::wind_tunnel(0.8);
    bc.ports[0].inflow_mode = crate::fluid::boundary::InflowMode::TotalPressurePlenum;
    let before = bc.to_uniform(
        Some((BoundaryEdge::Left, 8, 24, BoundaryKind::Inflow)),
        Some(0),
    );
    assert_eq!(before.hover_meta & 0x0f, BoundaryEdge::Left as u32);
    assert_eq!(before.selected_meta & 0x0f, BoundaryEdge::Left as u32);
    let mut fluid = fluid;
    fluid.boundary = bc;
    fluid.write_boundary_uniform(
        &queue,
        Some((BoundaryEdge::Left, 8, 24, BoundaryKind::Inflow)),
        Some(0),
    );
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let after: Vec<BoundaryUniform> = readback_vec(&device, &queue, &fluid.boundary_uniform_buf, 1);
    assert_eq!(after[0].hover_meta & 0x0f, BoundaryEdge::Left as u32);
    assert_eq!(after[0].selected_meta & 0x0f, BoundaryEdge::Left as u32);
    assert!((after[0].overlay_ranges[2] - 0.0).abs() < 1e-6);
    assert!((after[0].overlay_ranges[3] - 1.0).abs() < 1e-6);
}

#[test]
fn scene_overflow_is_rejected_with_notice() {
    use crate::fluid::emitter::{EmitterGpu, MAX_EMITTERS};
    use crate::fluid::solid::MAX_SOLID_SHAPES;
    let mut scene = SceneObjects::default();
    for i in 0..MAX_SOLID_SHAPES {
        scene.push_solid(ShapeGpu::circle(0.1, 0.1, 0.01 + i as f32 * 1e-4));
    }
    assert_eq!(scene.shapes.len(), MAX_SOLID_SHAPES);
    assert!(scene.push_solid(ShapeGpu::circle(0.2, 0.2, 0.02)).is_none());
    assert!(
        scene
            .notice
            .as_deref()
            .unwrap_or("")
            .contains("Obstacle limit")
    );
    scene.notice = None;
    for _ in 0..MAX_EMITTERS {
        scene.push_emitter(EmitterGpu::fan([0.5, 0.5], [1.0, 0.0], 0.5, 0.03));
    }
    assert_eq!(scene.emitters.len(), MAX_EMITTERS);
    assert!(
        scene
            .push_emitter(EmitterGpu::fan([0.5, 0.5], [1.0, 0.0], 0.5, 0.03))
            .is_none()
    );
    assert!(
        scene
            .notice
            .as_deref()
            .unwrap_or("")
            .contains("Emitter limit")
    );
}
