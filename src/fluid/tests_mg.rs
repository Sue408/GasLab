use super::tests::{create_headless_device, readback_vec};
use super::*;
use crate::config::{FIXED_DT, PressureSolverKind};
use crate::fluid::fields::{GridDims, SourceUniform};
use crate::fluid::solid::ShapeGpu;

struct DivMetrics {
    pre_max: f32,
    post_max: f32,
    post_rms: f64,
    u: Vec<f32>,
    v: Vec<f32>,
}

fn run_projection_scenario(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    dims: GridDims,
    solver: PressureSolverKind,
    rbgs_iters: u32,
    shapes: &[ShapeGpu],
    source: SourceUniform,
) -> DivMetrics {
    let mut fluid = GpuFluid::new(device, dims);
    fluid.pressure_solver = solver;
    fluid.rbgs_iters = rbgs_iters;

    let idle = SourceUniform {
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };

    // Fully land obstacles (s -> 1.0) in 1 step using very small tau_land
    if !shapes.is_empty() {
        fluid.write_solid_uniform(queue, FIXED_DT, 1e-4, shapes, None);
        fluid.write_step_uniforms(queue, FIXED_DT, 0.0, 0.0, 0.0, idle);
        let mut enc = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
        queue.submit(std::iter::once(enc.finish()));
    }

    fluid.write_solid_uniform(queue, FIXED_DT, 1e-4, shapes, None);
    fluid.write_step_uniforms(queue, FIXED_DT, 0.0, 0.0, 0.0, source);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    let pre_div: Vec<f32> = readback_vec(device, queue, &fluid.buffers.div, dims.vel_cells());
    let pre_max = pre_div.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));

    let u: Vec<f32> = readback_vec(device, queue, fluid.buffers.u.read(), dims.u_faces());
    let v: Vec<f32> = readback_vec(device, queue, fluid.buffers.v.read(), dims.v_faces());
    let s: Vec<f32> = readback_vec(
        device,
        queue,
        &fluid.buffers.solid_fraction,
        dims.vel_cells(),
    );

    let n = dims.vel_n as usize;
    let dx = dims.dx();
    let mut post_max = 0.0_f32;
    let mut sum_sq = 0.0_f64;
    let mut fluid_cells = 0usize;
    for j in 0..n {
        for i in 0..n {
            if s[j * n + i] >= 0.98 {
                continue;
            }
            let d = ((u[j * (n + 1) + i + 1] - u[j * (n + 1) + i])
                + (v[(j + 1) * n + i] - v[j * n + i]))
                / dx;
            assert!(d.is_finite(), "non-finite divergence at ({i}, {j})");
            post_max = post_max.max(d.abs());
            sum_sq += f64::from(d) * f64::from(d);
            fluid_cells += 1;
        }
    }
    let post_rms = (sum_sq / fluid_cells.max(1) as f64).sqrt();
    DivMetrics {
        pre_max,
        post_max,
        post_rms,
        u,
        v,
    }
}

fn vel_rel_diff(a: &DivMetrics, b: &DivMetrics) -> f64 {
    let mut diff_sq = 0.0_f64;
    let mut norm_sq = 0.0_f64;
    for (&x, &y) in a.u.iter().zip(b.u.iter()).chain(a.v.iter().zip(b.v.iter())) {
        let d = f64::from(x - y);
        diff_sq += d * d;
        norm_sq += f64::from(y) * f64::from(y);
    }
    (diff_sq / norm_sq.max(1e-12)).sqrt()
}

#[test]
fn multigrid_empty_box_matches_rbsor_and_scales_to_256() {
    let (device, queue) = create_headless_device();

    // 64x64 exact comparison against high-iter RB-SOR ground truth
    let dims64 = GridDims::new(64, 64);
    let src64 = SourceUniform {
        pos_uv: [0.52, 0.50],
        prev_uv: [0.48, 0.50],
        delta_uv: [0.04, 0.0],
        radius_uv: 0.08,
        strength: 0.8,
        mode: 3,
        dt: FIXED_DT,
        vel_n: dims64.vel_n,
        tracer_n: dims64.tracer_n,
        ..Default::default()
    };
    let mg64 = run_projection_scenario(
        &device,
        &queue,
        dims64,
        PressureSolverKind::Multigrid,
        0,
        &[],
        src64,
    );
    let ref64 = run_projection_scenario(
        &device,
        &queue,
        dims64,
        PressureSolverKind::Rbgs,
        320,
        &[],
        src64,
    );
    let rel = vel_rel_diff(&mg64, &ref64);
    assert!(
        mg64.post_max < mg64.pre_max * 0.005 && mg64.post_rms < 0.01,
        "MG 64x64 residual too high: pre_max={}, post_max={}, post_rms={}",
        mg64.pre_max,
        mg64.post_max,
        mg64.post_rms
    );
    assert!(
        rel < 0.01,
        "MG 64x64 velocity diverges from RB-SOR ground truth: rel_diff={rel}"
    );

    // 256x256 scaling check: MG should easily beat default 64-iter RBGS
    let dims256 = GridDims::new(256, 256);
    let src256 = SourceUniform {
        vel_n: dims256.vel_n,
        tracer_n: dims256.tracer_n,
        ..src64
    };
    let mg256 = run_projection_scenario(
        &device,
        &queue,
        dims256,
        PressureSolverKind::Multigrid,
        0,
        &[],
        src256,
    );
    let rbgs256 = run_projection_scenario(
        &device,
        &queue,
        dims256,
        PressureSolverKind::Rbgs,
        DEFAULT_RBGS_ITERS,
        &[],
        src256,
    );
    assert!(
        mg256.post_rms < rbgs256.post_rms * 0.25 && mg256.post_max < mg256.pre_max * 0.01,
        "MG 256x256 should outperform 64-iter RB-SOR: mg_rms={}, rbgs_rms={}, mg_max={}, pre_max={}",
        mg256.post_rms,
        rbgs256.post_rms,
        mg256.post_max,
        mg256.pre_max
    );
}

#[test]
fn multigrid_with_circle_obstacle_matches_rbsor() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let shapes = [ShapeGpu::circle(0.55, 0.50, 0.14)];
    let src = SourceUniform {
        pos_uv: [0.32, 0.50],
        prev_uv: [0.26, 0.50],
        delta_uv: [0.06, 0.0],
        radius_uv: 0.09,
        strength: 0.9,
        mode: 3,
        dt: FIXED_DT,
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };

    let mg = run_projection_scenario(
        &device,
        &queue,
        dims,
        PressureSolverKind::Multigrid,
        0,
        &shapes,
        src,
    );
    let reference = run_projection_scenario(
        &device,
        &queue,
        dims,
        PressureSolverKind::Rbgs,
        360,
        &shapes,
        src,
    );
    let rel = vel_rel_diff(&mg, &reference);
    assert!(
        mg.post_max < mg.pre_max * 0.01 && mg.post_rms < 0.02,
        "MG circle obstacle residual too high: pre_max={}, post_max={}, post_rms={}",
        mg.pre_max,
        mg.post_max,
        mg.post_rms
    );
    assert!(
        rel < 0.015,
        "MG circle obstacle velocity diverges from RB-SOR truth: rel_diff={rel}"
    );
}

#[test]
fn multigrid_preserves_flow_through_narrow_slit() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    // Two vertical wall slabs leaving a 2-cell-wide slit at y in [0.484, 0.516]
    let shapes = [
        ShapeGpu::rect_from_corners([0.46, 0.0], [0.54, 0.48]),
        ShapeGpu::rect_from_corners([0.46, 0.52], [0.54, 1.0]),
    ];
    let src = SourceUniform {
        pos_uv: [0.30, 0.50],
        prev_uv: [0.24, 0.50],
        delta_uv: [0.06, 0.0],
        radius_uv: 0.10,
        strength: 1.0,
        mode: 3,
        dt: FIXED_DT,
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };

    let mg = run_projection_scenario(
        &device,
        &queue,
        dims,
        PressureSolverKind::Multigrid,
        0,
        &shapes,
        src,
    );
    let reference = run_projection_scenario(
        &device,
        &queue,
        dims,
        PressureSolverKind::Rbgs,
        420,
        &shapes,
        src,
    );

    // Verify positive flux actually passes through the narrow slit at i = 32, j = 32
    let slit_u_mg = mg.u[32 * 65 + 32];
    let slit_u_ref = reference.u[32 * 65 + 32];
    let rel = vel_rel_diff(&mg, &reference);

    assert!(
        slit_u_mg > 0.05 && (slit_u_mg - slit_u_ref).abs() < slit_u_ref.abs() * 0.12 + 0.02,
        "MG choked or distorted narrow slit flow: slit_u_mg={slit_u_mg}, slit_u_ref={slit_u_ref}"
    );
    assert!(
        mg.post_max < mg.pre_max * 0.015 && mg.post_rms < 0.03,
        "MG narrow slit residual too high: pre_max={}, post_max={}, post_rms={}",
        mg.pre_max,
        mg.post_max,
        mg.post_rms
    );
    assert!(
        rel < 0.02,
        "MG narrow slit velocity diverges from RB-SOR truth: rel_diff={rel}"
    );
}

#[test]
fn multigrid_handles_enclosed_cavity_nullspace_cleanly() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    // Four walls sealing an interior fluid cavity around [0.34, 0.66]^2
    let shapes = [
        ShapeGpu::rect_from_corners([0.26, 0.26], [0.74, 0.34]),
        ShapeGpu::rect_from_corners([0.26, 0.66], [0.74, 0.74]),
        ShapeGpu::rect_from_corners([0.26, 0.26], [0.34, 0.74]),
        ShapeGpu::rect_from_corners([0.66, 0.26], [0.74, 0.74]),
    ];
    // Stir right inside the sealed cavity!
    let src = SourceUniform {
        pos_uv: [0.52, 0.50],
        prev_uv: [0.46, 0.50],
        delta_uv: [0.06, 0.0],
        radius_uv: 0.07,
        strength: 0.9,
        mode: 3,
        dt: FIXED_DT,
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };

    let mg = run_projection_scenario(
        &device,
        &queue,
        dims,
        PressureSolverKind::Multigrid,
        0,
        &shapes,
        src,
    );
    let reference = run_projection_scenario(
        &device,
        &queue,
        dims,
        PressureSolverKind::Rbgs,
        360,
        &shapes,
        src,
    );
    let rel = vel_rel_diff(&mg, &reference);

    assert!(
        mg.post_max < mg.pre_max * 0.015 && mg.post_rms < 0.03,
        "MG enclosed cavity residual too high: pre_max={}, post_max={}, post_rms={}",
        mg.pre_max,
        mg.post_max,
        mg.post_rms
    );
    assert!(
        rel < 0.02,
        "MG enclosed cavity diverges from RB-SOR truth: rel_diff={rel}"
    );
}
