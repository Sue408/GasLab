use super::tests::{create_headless_device, readback_vec};
use super::*;
use crate::config::FIXED_DT;
use crate::fluid::fields::{GridDims, SourceUniform, srgb_to_oklab};

#[test]
fn default_64_iter_rbsor_reduces_divergence_cleanly() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.pressure_solver = PressureSolverKind::Rbgs;
    assert_eq!(fluid.rbgs_iters, DEFAULT_RBGS_ITERS);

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

    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, src);
    let mut encoder = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut encoder, 0.0, 0.0, true);
    queue.submit(std::iter::once(encoder.finish()));

    let pre_div: Vec<f32> = readback_vec(&device, &queue, &fluid.buffers.div, dims.vel_cells());
    let pre_max = pre_div.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));

    let u: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.u.read(), dims.u_faces());
    let v: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.v.read(), dims.v_faces());
    let n = dims.vel_n as usize;
    let dx = dims.dx();

    let mut post_max = 0.0_f32;
    let mut sum_sq = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            let d = ((u[j * (n + 1) + i + 1] - u[j * (n + 1) + i])
                + (v[(j + 1) * n + i] - v[j * n + i]))
                / dx;
            post_max = post_max.max(d.abs());
            sum_sq += f64::from(d) * f64::from(d);
        }
    }
    let post_rms = (sum_sq / dims.vel_cells() as f64).sqrt();

    // Even from a cold start at default 64 iters, local divergence drops sharply (>90%).
    assert!(
        post_max < pre_max * 0.10 && post_rms < 0.5,
        "default 64-iter RB-SOR residual too high: pre_max={pre_max}, post_max={post_max}, post_rms={post_rms}"
    );
}

#[test]
fn dual_res_tracer_advects_with_nonzero_velocity() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 128);
    let mut fluid = GpuFluid::new(&device, dims);

    let amber = srgb_to_oklab([246.0 / 255.0, 189.0 / 255.0, 79.0 / 255.0]);
    // Inject smoke puff at (0.35, 0.50)
    let puff = SourceUniform {
        pos_uv: [0.35, 0.50],
        prev_uv: [0.35, 0.50],
        radius_uv: 0.06,
        strength: 0.9,
        color_oklab: amber,
        mode: 1,
        dt: FIXED_DT * 4.0,
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, puff);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    // Push rightward with Stir at (0.35, 0.50)
    let push = SourceUniform {
        pos_uv: [0.39, 0.50],
        prev_uv: [0.33, 0.50],
        delta_uv: [0.06, 0.0],
        radius_uv: 0.10,
        strength: 1.0,
        mode: 3,
        dt: FIXED_DT,
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, push);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    let idle = SourceUniform {
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    for _ in 0..20 {
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, idle);
        let mut enc = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
        queue.submit(std::iter::once(enc.finish()));
    }

    let tracer: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let tn = dims.tracer_n as usize;
    let tdx = 1.0 / tn as f64;
    let (mut x_num, mut mass) = (0.0_f64, 0.0_f64);
    for j in 0..tn {
        for i in 0..tn {
            let c = tracer[j * tn + i];
            assert!(
                c.iter().all(|v| v.is_finite()),
                "NaN/Inf in dual-res tracer at ({i}, {j})"
            );
            let s = f64::from(c[3]);
            x_num += (i as f64 + 0.5) * tdx * s;
            mass += s;
        }
    }
    let cx = x_num / mass.max(1e-9);
    assert!(mass > 1.0, "smoke mass vanished during advection: {mass}");
    assert!(
        cx > 0.37,
        "dual-res tracer should advect rightward past 0.37, got cx={cx}"
    );
}

#[test]
fn tracer_saturation_cap_and_local_erase_behave_cleanly() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);

    let cyan = srgb_to_oklab([98.0 / 255.0, 234.0 / 255.0, 211.0 / 255.0]);
    let add = SourceUniform {
        pos_uv: [0.50, 0.50],
        prev_uv: [0.50, 0.50],
        radius_uv: 0.08,
        strength: 1.0,
        color_oklab: cyan,
        mode: 1,
        dt: FIXED_DT * 4.0,
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    for _ in 0..15 {
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, add);
        let mut enc = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut enc, 0.0, 0.0, true);
        queue.submit(std::iter::once(enc.finish()));
    }

    let sat: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let max_sat = sat.iter().fold(0.0_f32, |acc, c| acc.max(c[3]));
    assert!(
        (1.45..=1.5001).contains(&max_sat),
        "tracer saturation cap violated: max_sat={max_sat} (expected ~1.5)"
    );

    let erase = SourceUniform {
        pos_uv: [0.50, 0.50],
        prev_uv: [0.50, 0.50],
        radius_uv: 0.12,
        strength: 1.0,
        mode: 2,
        dt: FIXED_DT * 4.0,
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    for _ in 0..15 {
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, erase);
        let mut enc = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut enc, 0.0, 0.0, true);
        queue.submit(std::iter::once(enc.finish()));
    }

    let erased: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let center_idx = 32 * 64 + 32;
    let center_smoke = erased[center_idx][3];
    let min_smoke = erased.iter().fold(f32::INFINITY, |acc, c| acc.min(c[3]));
    assert!(
        min_smoke >= 0.0 && center_smoke < 0.05,
        "local erase failed: min_smoke={min_smoke}, center_smoke={center_smoke}"
    );
}

#[test]
fn stir_rmb_absorbs_local_momentum_cleanly() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);

    let push = SourceUniform {
        pos_uv: [0.54, 0.50],
        prev_uv: [0.46, 0.50],
        delta_uv: [0.08, 0.0],
        radius_uv: 0.12,
        strength: 1.0,
        mode: 3,
        dt: FIXED_DT,
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, push);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    let before: Vec<SimStats> = readback_vec(&device, &queue, &fluid.buffers.stats, 1);
    assert!(
        before[0].max_speed > 0.2,
        "initial stir should produce strong speed, got {}",
        before[0].max_speed
    );

    // Hold Stir RMB (mode=6) over the stirred region for 24 substeps (0.2s)
    let damp = SourceUniform {
        pos_uv: [0.50, 0.50],
        prev_uv: [0.50, 0.50],
        delta_uv: [0.0, 0.0],
        radius_uv: 0.18,
        strength: 0.9,
        mode: 6,
        dt: FIXED_DT,
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    for _ in 0..24 {
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, damp);
        let mut enc = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut enc, 0.0, 0.0, true);
        queue.submit(std::iter::once(enc.finish()));
    }

    let after: Vec<SimStats> = readback_vec(&device, &queue, &fluid.buffers.stats, 1);
    assert!(
        after[0].max_speed.is_finite() && after[0].max_speed < before[0].max_speed * 0.25,
        "Stir RMB momentum absorption failed: before={}, after={}",
        before[0].max_speed,
        after[0].max_speed
    );
}

#[test]
fn separate_clear_flow_and_solids_preserve_other_fields() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    let shapes = [crate::fluid::solid::ShapeGpu::circle(0.75, 0.50, 0.08)];

    let cyan = srgb_to_oklab([98.0 / 255.0, 234.0 / 255.0, 211.0 / 255.0]);
    let puff = SourceUniform {
        pos_uv: [0.35, 0.50],
        prev_uv: [0.30, 0.50],
        delta_uv: [0.05, 0.0],
        radius_uv: 0.09,
        strength: 1.0,
        color_oklab: cyan,
        mode: 1,
        dt: FIXED_DT * 4.0,
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &shapes, None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, puff);
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..3 {
        fluid.encode_step(&mut enc, 0.0, 0.0, true);
    }
    queue.submit(std::iter::once(enc.finish()));

    // Clear flow only: velocity/pressure/vorticity reset to 0, tracer & solid remain intact.
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.clear_flow(&mut enc);
    fluid.encode_reduce(&mut enc);
    queue.submit(std::iter::once(enc.finish()));

    let stats: Vec<SimStats> = readback_vec(&device, &queue, &fluid.buffers.stats, 1);
    let s_buf: Vec<f32> = readback_vec(
        &device,
        &queue,
        &fluid.buffers.solid_fraction,
        dims.vel_cells(),
    );
    let max_solid = s_buf.iter().copied().fold(0.0_f32, f32::max);
    assert!(
        stats[0].max_speed == 0.0 && stats[0].max_pressure == 0.0 && stats[0].max_vort == 0.0,
        "clear_flow must zero velocity/pressure/vorticity: {:?}",
        stats[0]
    );
    assert!(
        stats[0].max_smoke > 0.2 && max_solid >= 0.98,
        "clear_flow must keep tracer & solids: max_smoke={}, max_solid={max_solid}",
        stats[0].max_smoke
    );

    // Clear solids only: solid_fraction zeroes out, tracer remains intact.
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.clear_solids(&mut enc);
    fluid.encode_reduce(&mut enc);
    queue.submit(std::iter::once(enc.finish()));

    let stats2: Vec<SimStats> = readback_vec(&device, &queue, &fluid.buffers.stats, 1);
    let s_buf2: Vec<f32> = readback_vec(
        &device,
        &queue,
        &fluid.buffers.solid_fraction,
        dims.vel_cells(),
    );
    let max_solid2 = s_buf2.iter().copied().fold(0.0_f32, f32::max);
    assert!(
        max_solid2 == 0.0 && stats2[0].max_smoke > 0.2,
        "clear_solids must zero solid_fraction while keeping tracer: max_solid={max_solid2}, max_smoke={}",
        stats2[0].max_smoke
    );
}
