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
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, push);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    let idle = SourceUniform {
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

#[test]
fn low_speed_residual_temp_with_vorticity_confinement_stays_smooth() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(128, 128);
    let run = |vort_eps: f32| -> (f32, f32, f32) {
        let mut fluid = GpuFluid::new(&device, dims);
        // Inject a weak residual temperature blob (~0.008 -> creeping ~0.015 u/s flow), then clear flow like pressing V.
        let weak_heat = SourceUniform {
            pos_uv: [0.5, 0.55],
            prev_uv: [0.5, 0.55],
            radius_uv: 0.10,
            strength: 0.04,
            mode: 4,
            dt: FIXED_DT,
            ..Default::default()
        };
        fluid.write_step_uniforms(&queue, FIXED_DT, vort_eps, 0.85, 0.05, weak_heat);
        let mut enc = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut enc, vort_eps, 0.85, true);
        fluid.clear_flow(&mut enc);
        queue.submit(std::iter::once(enc.finish()));

        fluid.write_step_uniforms(
            &queue,
            FIXED_DT,
            vort_eps,
            0.85,
            0.05,
            SourceUniform::default(),
        );
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..180 {
            fluid.encode_step(&mut enc, vort_eps, 0.85, false);
        }
        queue.submit(std::iter::once(enc.finish()));

        let omega: Vec<f32> = readback_vec(&device, &queue, &fluid.buffers.omega, dims.vel_cells());
        let stats: Vec<SimStats> = readback_vec(&device, &queue, &fluid.buffers.stats, 1);
        let n = dims.vel_n as usize;
        let mut max_neighbor_jump = 0.0_f32;
        for j in 2..(n - 2) {
            for i in 2..(n - 2) {
                let w = omega[j * n + i];
                assert!(w.is_finite(), "non-finite vorticity at ({i}, {j})");
                max_neighbor_jump = max_neighbor_jump.max((w - omega[j * n + i + 1]).abs());
            }
        }
        (stats[0].max_speed, stats[0].max_vort, max_neighbor_jump)
    };

    let (spd0, vort0, jump0) = run(0.0);
    let (spd1, vort1, jump1) = run(0.35);
    assert!(
        vort1 <= vort0 * 1.15 + 0.05 && jump1 <= jump0 * 1.15 + 0.02,
        "creeping flow should not self-excite vorticity speckles: baseline(spd={spd0:.4}, vort={vort0:.4}, jump={jump0:.4}) vs vc(spd={spd1:.4}, vort={vort1:.4}, jump={jump1:.4})"
    );
}

#[test]
fn clear_temperature_and_reset_boundaries_are_independent() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    let bc = crate::fluid::boundary::BoundaryConfig::wind_tunnel(0.85);
    fluid.boundary = bc.clone();
    fluid.write_boundary_uniform(&queue, None, None);

    let heat = SourceUniform {
        pos_uv: [0.4, 0.5],
        prev_uv: [0.4, 0.5],
        radius_uv: 0.10,
        strength: 1.0,
        mode: 4,
        dt: FIXED_DT * 4.0,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.85, 0.0, heat);
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..4 {
        fluid.encode_step(&mut enc, 0.0, 0.85, true);
    }
    queue.submit(std::iter::once(enc.finish()));

    let mut scene = crate::scene::SceneObjects {
        boundary: bc,
        ..Default::default()
    };
    let mut pending = crate::input::PendingClears {
        temperature: true,
        boundaries: true,
        ..Default::default()
    };
    let mut enc = device.create_command_encoder(&Default::default());
    pending.apply(&mut fluid, &mut scene, &mut enc);
    queue.submit(std::iter::once(enc.finish()));

    let stats: Vec<SimStats> = readback_vec(&device, &queue, &fluid.buffers.stats, 1);
    assert!(
        stats[0].min_temp == 0.0 && stats[0].max_temp == 0.0,
        "clear_temperature must zero temperature: {:?}",
        stats[0]
    );
    assert!(
        stats[0].max_speed > 0.05,
        "clear_temperature must keep velocity intact: {:?}",
        stats[0]
    );
    assert!(
        scene.boundary.ports.is_empty() && fluid.boundary.ports.is_empty(),
        "reset boundaries must restore closed walls"
    );
}

fn inject_incompressible(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    fluid: &mut GpuFluid,
    mode: u32,
) {
    let src = SourceUniform {
        pos_uv: [0.5, 0.5],
        prev_uv: [0.5, 0.5],
        radius_uv: 0.12,
        strength: 1.0,
        mode,
        dt: FIXED_DT * 4.0,
        ..Default::default()
    };
    fluid.write_solid_uniform(queue, FIXED_DT, 0.02, &[], None);
    fluid.write_step_uniforms(queue, FIXED_DT, 0.0, 0.0, 0.0, src);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));
}

fn incompressible_clear_sums(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    fluid: &GpuFluid,
    dims: GridDims,
) -> (f64, f64, f64) {
    let tracer: Vec<[f32; 4]> = readback_vec(
        device,
        queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let temp: Vec<[f32; 4]> = readback_vec(
        device,
        queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    );
    let smoke = tracer.iter().map(|c| f64::from(c[3])).sum();
    let heat = temp.iter().map(|c| f64::from(c[0].abs())).sum();
    let fuel = temp.iter().map(|c| f64::from(c[1])).sum();
    (smoke, heat, fuel)
}

#[test]
fn incompressible_clear_temperature_and_clear_tracer_keep_their_own_channels() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.write_boundary_uniform(&queue, None, None);

    inject_incompressible(&device, &queue, &mut fluid, 1);
    inject_incompressible(&device, &queue, &mut fluid, 7);
    inject_incompressible(&device, &queue, &mut fluid, 4);
    let (smoke, heat, fuel) = incompressible_clear_sums(&device, &queue, &fluid, dims);
    assert!(
        smoke > 1e-3 && heat > 1e-2 && fuel > 1e-2,
        "fixture missing: smoke={smoke} heat={heat} fuel={fuel}"
    );

    let mut enc = device.create_command_encoder(&Default::default());
    fluid.clear_temperature(&mut enc);
    queue.submit(std::iter::once(enc.finish()));
    let (smoke, heat, fuel) = incompressible_clear_sums(&device, &queue, &fluid, dims);
    assert!(
        heat <= 1e-5,
        "clear_temperature must zero temperature, got {heat}"
    );
    assert!(
        fuel > 1e-2,
        "clear_temperature must preserve fuel, got {fuel}"
    );
    assert!(
        smoke > 1e-3,
        "clear_temperature must preserve smoke, got {smoke}"
    );

    inject_incompressible(&device, &queue, &mut fluid, 4);
    inject_incompressible(&device, &queue, &mut fluid, 7);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.clear_tracer(&mut enc);
    queue.submit(std::iter::once(enc.finish()));
    let (smoke, heat, fuel) = incompressible_clear_sums(&device, &queue, &fluid, dims);
    assert!(smoke <= 1e-6, "clear_tracer must zero smoke, got {smoke}");
    assert!(
        fuel <= 1e-5,
        "clear_tracer must clear the incompressible fuel channel, got {fuel}"
    );
    assert!(
        heat > 1e-2,
        "clear_tracer must preserve temperature, got {heat}"
    );
}

#[test]
fn compressible_clear_temperature_resets_flow_but_preserves_smoke_tracer() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.solver_mode = SolverMode::Compressible;
    fluid.write_boundary_uniform(&queue, None, None);

    let smoke_src = SourceUniform {
        pos_uv: [0.5, 0.5],
        prev_uv: [0.5, 0.5],
        radius_uv: 0.12,
        strength: 1.0,
        mode: 1,
        dt: FIXED_DT * 4.0,
        color_oklab: srgb_to_oklab([0.8, 0.2, 0.1]),
        ..Default::default()
    };
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, smoke_src);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    let blast_src = SourceUniform {
        pos_uv: [0.5, 0.5],
        prev_uv: [0.5, 0.5],
        radius_uv: 0.08,
        strength: 9.0,
        mode: 4,
        dt: FIXED_DT * 4.0,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, blast_src);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    let tracer_before: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let smoke_before: f64 = tracer_before.iter().map(|c| f64::from(c[3])).sum();
    let conserved_before: Vec<[f32; 4]> =
        fluid.unpack_compressible_visible(&readback_vec::<[f32; 4]>(
            &device,
            &queue,
            fluid.compressible_conserved().expect("conserved buffer"),
            fluid.compressible_total_cells(),
        ));
    let hot_rho = conserved_before
        .iter()
        .map(|c| c[0])
        .fold(0.0_f32, f32::max);
    assert!(smoke_before > 1e-3, "fixture smoke missing: {smoke_before}");
    assert!(hot_rho > 1.01, "fixture blast missing: max rho={hot_rho}");

    let mut enc = device.create_command_encoder(&Default::default());
    fluid.clear_temperature(&mut enc);
    queue.submit(std::iter::once(enc.finish()));

    let tracer_after: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let smoke_after: f64 = tracer_after.iter().map(|c| f64::from(c[3])).sum();
    let temp_after: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    );
    let conserved_after: Vec<[f32; 4]> =
        fluid.unpack_compressible_visible(&readback_vec::<[f32; 4]>(
            &device,
            &queue,
            fluid.compressible_conserved().expect("conserved buffer"),
            fluid.compressible_total_cells(),
        ));
    assert!(
        (smoke_after - smoke_before).abs() < smoke_before * 0.05,
        "clear_temperature in Supersonic must preserve smoke tracer: before={smoke_before} after={smoke_after}"
    );
    assert!(
        temp_after.iter().all(|c| c.iter().all(|v| v.abs() <= 1e-6)),
        "clear_temperature in Supersonic must zero shared temperature/fuel fields"
    );
    let max_mom = conserved_after
        .iter()
        .map(|c| c[1].abs().max(c[2].abs()))
        .fold(0.0_f32, f32::max);
    let rho_dev = conserved_after
        .iter()
        .map(|c| (c[0] - 1.0).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_mom < 1e-4 && rho_dev < 1e-4,
        "clear_temperature in Supersonic must reset conserved flow to ambient: max_mom={max_mom} rho_dev={rho_dev}"
    );
}

#[test]
fn compressible_clear_tracer_zeros_smoke_but_keeps_conserved_flow_and_temperature() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.solver_mode = SolverMode::Compressible;
    fluid.write_boundary_uniform(&queue, None, None);
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);

    let smoke_src = SourceUniform {
        pos_uv: [0.5, 0.5],
        prev_uv: [0.5, 0.5],
        radius_uv: 0.12,
        strength: 1.0,
        mode: 1,
        dt: FIXED_DT * 4.0,
        color_oklab: srgb_to_oklab([0.8, 0.2, 0.1]),
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, smoke_src);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    let blast = SourceUniform {
        pos_uv: [0.5, 0.5],
        prev_uv: [0.5, 0.5],
        radius_uv: 0.08,
        strength: 9.0,
        mode: 4,
        dt: FIXED_DT * 4.0,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, blast);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    let tracer_before: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let smoke_before: f64 = tracer_before.iter().map(|c| f64::from(c[3])).sum();
    let temp_before: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    );
    let temp_sum_before: f64 = temp_before.iter().map(|c| f64::from(c[0].abs())).sum();
    let conserved_before: Vec<[f32; 4]> =
        fluid.unpack_compressible_visible(&readback_vec::<[f32; 4]>(
            &device,
            &queue,
            fluid.compressible_conserved().expect("conserved buffer"),
            fluid.compressible_total_cells(),
        ));
    let rho_max_before = conserved_before
        .iter()
        .map(|c| c[0])
        .fold(0.0_f32, f32::max);
    assert!(smoke_before > 1e-3, "fixture smoke missing: {smoke_before}");
    assert!(temp_sum_before > 1e-2 && rho_max_before > 1.01);

    let mut enc = device.create_command_encoder(&Default::default());
    fluid.clear_tracer(&mut enc);
    queue.submit(std::iter::once(enc.finish()));

    let tracer_after: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let smoke_after: f64 = tracer_after.iter().map(|c| f64::from(c[3])).sum();
    let temp_after: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    );
    let temp_sum_after: f64 = temp_after.iter().map(|c| f64::from(c[0].abs())).sum();
    let conserved_after: Vec<[f32; 4]> =
        fluid.unpack_compressible_visible(&readback_vec::<[f32; 4]>(
            &device,
            &queue,
            fluid.compressible_conserved().expect("conserved buffer"),
            fluid.compressible_total_cells(),
        ));
    let rho_max_after = conserved_after.iter().map(|c| c[0]).fold(0.0_f32, f32::max);
    assert!(
        smoke_after <= 1e-6,
        "compressible clear_tracer must zero smoke, got {smoke_after}"
    );
    assert!(
        (temp_sum_after - temp_sum_before).abs() < 1e-4,
        "compressible clear_tracer must preserve temperature field: before={temp_sum_before} after={temp_sum_after}"
    );
    assert!(
        (rho_max_after - rho_max_before).abs() < 1e-4,
        "compressible clear_tracer must preserve conserved flow: before={rho_max_before} after={rho_max_after}"
    );
}
