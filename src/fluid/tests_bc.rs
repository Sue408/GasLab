use super::boundary::BoundaryConfig;
use super::tests::{create_headless_device, readback_vec};
use super::*;
use crate::config::{FIXED_DT, PressureSolverKind};
use crate::fluid::fields::{GridDims, SourceUniform, srgb_to_oklab};
use crate::fluid::solid::ShapeGpu;

fn measure_div_and_flux(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    fluid: &GpuFluid,
) -> (f32, f64, f64, f64) {
    let dims = fluid.dims();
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

    let mut max_div = 0.0_f32;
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
            max_div = max_div.max(d.abs());
            sum_sq += f64::from(d) * f64::from(d);
            fluid_cells += 1;
        }
    }
    let rms_div = (sum_sq / fluid_cells.max(1) as f64).sqrt();

    let mut flux_in = 0.0_f64;
    let mut flux_out = 0.0_f64;
    for j in 0..n {
        flux_in += f64::from(u[j * (n + 1)]);
        flux_out += f64::from(u[j * (n + 1) + n]);
    }
    (max_div, rms_div, flux_in / n as f64, flux_out / n as f64)
}

#[test]
fn wind_tunnel_uniform_flow_converges_for_mg_and_rbsor() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let inflow_u = 1.0_f32;

    for (solver, iters) in [
        (PressureSolverKind::Multigrid, 0),
        (PressureSolverKind::Rbgs, 480),
    ] {
        let mut fluid = GpuFluid::new(&device, dims);
        fluid.pressure_solver = solver;
        fluid.rbgs_iters = iters;
        fluid.boundary = BoundaryConfig::wind_tunnel(inflow_u);

        let idle = SourceUniform {
            vel_n: dims.vel_n,
            tracer_n: dims.tracer_n,
            ..Default::default()
        };
        fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, idle);

        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..8 {
            fluid.encode_step(&mut enc, 0.0, 0.0, false);
        }
        queue.submit(std::iter::once(enc.finish()));

        let (max_div, rms_div, mean_in, mean_out) = measure_div_and_flux(&device, &queue, &fluid);
        assert!(
            max_div < 0.02 && rms_div < 0.005,
            "{solver:?} wind tunnel divergence too high: max={max_div}, rms={rms_div}"
        );
        assert!(
            (mean_in - f64::from(inflow_u)).abs() < 1e-4
                && (mean_out - f64::from(inflow_u)).abs() < 0.02,
            "{solver:?} wind tunnel flux mismatch: mean_in={mean_in}, mean_out={mean_out}"
        );
    }
}

#[test]
fn wind_tunnel_with_cylinder_conserves_flux_and_stays_divergence_free() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let inflow_u = 0.9_f32;
    let shapes = [ShapeGpu::circle(0.32, 0.50, 0.09)];

    let mut fluid = GpuFluid::new(&device, dims);
    fluid.boundary = BoundaryConfig::wind_tunnel(inflow_u);
    let idle = SourceUniform {
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };

    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &shapes, None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.35, 0.0, 0.0, idle);
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..20 {
        fluid.encode_step(&mut enc, 0.35, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let (max_div, rms_div, mean_in, mean_out) = measure_div_and_flux(&device, &queue, &fluid);
    assert!(
        max_div < 0.05 && rms_div < 0.01,
        "wind tunnel + cylinder divergence too high: max={max_div}, rms={rms_div}"
    );
    assert!(
        (mean_in - mean_out).abs() < 0.02,
        "wind tunnel + cylinder flux conservation violated: in={mean_in}, out={mean_out}"
    );
}

#[test]
fn outflow_boundary_flushes_tracer_cleanly_without_edge_sticking() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.boundary = BoundaryConfig::wind_tunnel(1.8);

    let cyan = srgb_to_oklab([98.0 / 255.0, 234.0 / 255.0, 211.0 / 255.0]);
    let puff = SourceUniform {
        pos_uv: [0.65, 0.50],
        prev_uv: [0.65, 0.50],
        radius_uv: 0.08,
        strength: 1.0,
        color_oklab: cyan,
        mode: 1,
        dt: FIXED_DT * 4.0,
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, puff);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    let init: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let init_mass: f64 = init.iter().map(|c| f64::from(c[3])).sum();
    assert!(
        init_mass > 10.0,
        "expected injected smoke mass, got {init_mass}"
    );

    let idle = SourceUniform {
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, idle);
    let mut enc = device.create_command_encoder(&Default::default());
    // At u = 1.8 and dt = 1/120, 60 steps moves 0.90 domain widths (> 0.35 remaining to right wall).
    for _ in 0..60 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let after: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let after_mass: f64 = after.iter().map(|c| f64::from(c[3])).sum();
    assert!(
        after_mass < init_mass * 0.02,
        "tracer failed to exit outflow boundary cleanly: init={init_mass}, after={after_mass}"
    );
}

#[test]
fn partial_wall_nozzle_and_vent_conserve_flux_and_stay_divergence_free() {
    use super::boundary::{BoundaryEdge, BoundaryKind};

    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);

    // Narrow 25% Inflow nozzle on Left middle + narrow 25% Outflow vent on Top right
    fluid
        .boundary
        .paint_span(BoundaryEdge::Left, 24, 40, BoundaryKind::Inflow, 1.2, None);
    fluid
        .boundary
        .paint_span(BoundaryEdge::Top, 40, 56, BoundaryKind::Outflow, 0.0, None);

    let idle = SourceUniform {
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, idle);

    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..16 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let u: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.u.read(), dims.u_faces());
    let v: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.v.read(), dims.v_faces());
    let n = dims.vel_n as usize;
    let dx = dims.dx();

    let mut max_div = 0.0_f32;
    for j in 0..n {
        for i in 0..n {
            let d = ((u[j * (n + 1) + i + 1] - u[j * (n + 1) + i])
                + (v[(j + 1) * n + i] - v[j * n + i]))
                / dx;
            assert!(d.is_finite(), "non-finite div at ({i}, {j})");
            max_div = max_div.max(d.abs());
        }
    }
    let flux_in: f64 = (0..n).map(|j| f64::from(u[j * (n + 1)])).sum();
    // Top outflow exits upward (-y), so outgoing flux is -v(i, 0)
    let flux_out: f64 = (0..n).map(|i| -f64::from(v[i])).sum();
    assert!(
        max_div < 0.06,
        "partial nozzle + vent divergence too high: max_div={max_div}"
    );
    assert!(
        (flux_in - flux_out).abs() < 0.5 && flux_in > 10.0,
        "partial nozzle + vent flux mismatch: in={flux_in}, out={flux_out}"
    );
}

#[test]
fn covering_inflow_with_outflow_on_same_edge_stays_stable_without_oscillation() {
    use super::boundary::{BoundaryEdge, BoundaryKind};

    let (device, queue) = create_headless_device();
    let dims = GridDims::new(512, 512);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.boundary = BoundaryConfig::wind_tunnel(0.85);

    let idle = SourceUniform {
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.60, 0.0, 0.0, idle);

    // Establish uniform wind tunnel flow first
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..10 {
        fluid.encode_step(&mut enc, 0.60, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    // Paint Outflow over bottom 80% of Left edge (directly touching top 20% Inflow on same edge!)
    fluid
        .boundary
        .paint_span(BoundaryEdge::Left, 12, 64, BoundaryKind::Outflow, 0.0, None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.60, 0.0, 0.0, idle);

    let mut pressures = Vec::new();
    let mut speeds = Vec::new();
    for _ in 0..80 {
        let mut enc = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut enc, 0.60, 0.0, false);
        queue.submit(std::iter::once(enc.finish()));
        let st: Vec<SimStats> = readback_vec(&device, &queue, &fluid.buffers.stats, 1);
        assert!(st[0].max_pressure.is_finite() && st[0].max_speed.is_finite());
        pressures.push(st[0].max_pressure);
        speeds.push(st[0].max_speed);
    }

    // After initial transient settles (steps 64..80), pressure and speed must NOT flicker/ring
    let tail_p = &pressures[64..];
    let tail_s = &speeds[64..];
    let max_p_jump = tail_p
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0_f32, f32::max);
    let max_s_jump = tail_s
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0_f32, f32::max);
    let last_p = *tail_p.last().unwrap();
    let last_s = *tail_s.last().unwrap();

    assert!(
        max_p_jump < 0.01 && max_s_jump < 0.02,
        "Inflow/Outflow junction flickered: last_p={last_p}, max_p_jump={max_p_jump}, last_s={last_s}, max_s_jump={max_s_jump}"
    );
}
