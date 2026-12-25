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
    fluid.write_solid_uniform(&queue, 0.02, &[], None);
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
    fluid.write_solid_uniform(&queue, 0.02, &[], None);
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
        crate::test_support::report_skip(
            "f16_visual_tracer_roundtrip_preserves_smoke_magnitude",
            "adapter does not expose SHADER_F16",
        );
        return;
    }
    let emitter = crate::fluid::emitter::EmitterGpu::smoke([0.5, 0.5], 0.07, 0.9, [0.85, 0.0, 0.0]);
    let obstacle = [crate::fluid::solid::ShapeGpu::circle(0.2, 0.2, 0.06)];
    fluid.write_solid_uniform(&queue, 0.02, &obstacle, None);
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
    fluid.write_solid_uniform(&queue, 0.02, &shapes, None);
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

#[test]
fn maccormack_velocity_retains_vortex_energy_and_mirror_symmetry() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.pressure_solver = crate::config::PressureSolverKind::Multigrid;
    fluid.write_solid_uniform(&queue, 0.02, &[], None);

    // Drive a clean symmetric moderate-speed vortex dipole along the horizontal centerline
    // so it stays in the chamber interior over 60 free-coasting steps.
    let stir = SourceUniform {
        pos_uv: [0.34, 0.50],
        prev_uv: [0.33, 0.50],
        delta_uv: [0.006, 0.0],
        radius_uv: 0.08,
        strength: 1.0,
        mode: 3,
        dt: FIXED_DT,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, stir);
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..4 {
        fluid.encode_step(&mut enc, 0.0, 0.0, true);
    }
    queue.submit(std::iter::once(enc.finish()));

    let ke_of = |fluid: &GpuFluid| -> (f64, f32) {
        let u: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.u.read(), dims.u_faces());
        let v: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.v.read(), dims.v_faces());
        let omega: Vec<f32> = readback_vec(&device, &queue, &fluid.buffers.omega, dims.vel_cells());
        let ke: f64 = u
            .iter()
            .chain(v.iter())
            .map(|&val| f64::from(val) * f64::from(val))
            .sum::<f64>()
            * 0.5;
        let peak_w = omega.iter().fold(0.0_f32, |m, &w| m.max(w.abs()));
        (ke, peak_w)
    };
    let (ke0, w0) = ke_of(&fluid);
    assert!(
        ke0 > 1.0 && w0 > 2.0,
        "initial vortex dipole should be energetic: ke0={ke0}, w0={w0}"
    );

    // Coast freely for 60 steps with zero viscosity and zero vorticity confinement.
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..60 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let (ke60, w60) = ke_of(&fluid);
    let u: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.u.read(), dims.u_faces());
    let v: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.v.read(), dims.v_faces());
    let n = dims.vel_n as usize;
    let mut max_u_asym = 0.0_f32;
    let mut max_v_asym = 0.0_f32;
    for j in 0..n {
        let mj = n - 1 - j;
        for i in 0..=n {
            max_u_asym = max_u_asym.max((u[j * (n + 1) + i] - u[mj * (n + 1) + i]).abs());
        }
    }
    for j in 0..=n {
        let mj = n - j;
        for i in 0..n {
            max_v_asym = max_v_asym.max((v[j * n + i] + v[mj * n + i]).abs());
        }
    }

    assert!(
        ke60.is_finite() && ke60 <= ke0 * 1.05 && ke60 >= ke0 * 0.70,
        "2nd-order MacCormack velocity should stay energy-stable and retain vortex KE: ke0={ke0:.3}, ke60={ke60:.3}"
    );
    assert!(
        w60.is_finite() && w60 >= w0 * 0.45,
        "vortex peak vorticity should stay sharp without vorticity confinement: w0={w0:.2}, w60={w60:.2}"
    );
    assert!(
        max_u_asym < 1e-5 && max_v_asym < 1e-5,
        "MacCormack velocity must preserve exact Y-mirror symmetry: u_asym={max_u_asym:.3e}, v_asym={max_v_asym:.3e}"
    );
}

#[test]
fn cubic_maccormack_tracer_preserves_sharp_filament_and_monotonicity() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 128);
    let color = crate::fluid::fields::srgb_to_oklab([0.98, 0.44, 0.52]);

    let run_advect = |single_pass: bool| -> (f32, f32, f32, f32) {
        let mut fluid = GpuFluid::new(&device, dims);
        fluid.pressure_solver = crate::config::PressureSolverKind::Multigrid;
        fluid.boundary = crate::fluid::boundary::BoundaryConfig::wind_tunnel(0.55);
        fluid.write_boundary_uniform(&queue, None, None);
        fluid.write_solid_uniform(&queue, 0.02, &[], None);
        fluid.tracer_single_pass = single_pass;

        // Warm up uniform rightward wind tunnel flow first.
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..16 {
            fluid.encode_step(&mut enc, 0.0, 0.0, false);
        }
        queue.submit(std::iter::once(enc.finish()));

        // Deposit a compact high-contrast colored smoke spot on the centerline.
        let puff = SourceUniform {
            pos_uv: [0.22, 0.50],
            prev_uv: [0.22, 0.50],
            delta_uv: [0.0, 0.0],
            radius_uv: 0.032,
            strength: 1.0,
            color_oklab: color,
            mode: 1,
            dt: FIXED_DT,
            ..Default::default()
        };
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, puff);
        let mut enc = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut enc, 0.0, 0.0, true);
        queue.submit(std::iter::once(enc.finish()));

        let initial: Vec<[f32; 4]> = readback_vec(
            &device,
            &queue,
            fluid.buffers.tracer.read(),
            dims.tracer_cells(),
        );
        let peak0 = initial.iter().fold(0.0_f32, |m, c| m.max(c[3]));

        // Advect the filament across ~0.35 of the chamber width.
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..75 {
            fluid.encode_step(&mut enc, 0.0, 0.0, false);
        }
        queue.submit(std::iter::once(enc.finish()));

        let after: Vec<[f32; 4]> = readback_vec(
            &device,
            &queue,
            fluid.buffers.tracer.read(),
            dims.tracer_cells(),
        );
        let mut min_smoke = f32::INFINITY;
        let mut peak = 0.0_f32;
        let mut max_asym = 0.0_f32;
        let tn = dims.tracer_n as usize;
        for j in 0..tn {
            let mj = tn - 1 - j;
            for i in 0..tn {
                let s = after[j * tn + i][3];
                min_smoke = min_smoke.min(s);
                peak = peak.max(s);
                max_asym = max_asym.max((s - after[mj * tn + i][3]).abs());
            }
        }
        (peak0, peak, min_smoke, max_asym)
    };

    let (peak0_cubic, peak_cubic, min_cubic, asym_cubic) = run_advect(false);
    let (_peak0_lin, peak_lin, _min_lin, _asym_lin) = run_advect(true);

    assert!(
        min_cubic >= 0.0 && peak_cubic <= peak0_cubic + 1e-4,
        "monotonic cubic MacCormack must not undershoot or overshoot: peak0={peak0_cubic}, peak={peak_cubic}, min={min_cubic}"
    );
    assert!(
        peak_cubic > peak_lin * 1.15,
        "cubic MacCormack should keep filaments much sharper than single-pass bilinear: cubic={peak_cubic:.4}, bilinear={peak_lin:.4}"
    );
    assert!(
        asym_cubic < 2e-5,
        "symmetric cubic tracer advection must preserve exact Y-mirror symmetry: asym={asym_cubic:.3e}"
    );
}
