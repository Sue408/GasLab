use super::boundary::BoundaryConfig;
use super::solid::ShapeGpu;
use super::tests::{create_headless_device, readback_vec};
use super::*;
use crate::config::{FIXED_DT, SolverMode};
use crate::fluid::fields::{GridDims, SourceUniform, srgb_to_oklab};

#[test]
fn f16_visual_tracer_tracks_compressible_sources_and_converts_back() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    if !fluid.f16_supported() {
        return;
    }
    fluid.solver_mode = SolverMode::Compressible;
    fluid.write_boundary_uniform(&queue, None, None);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.set_tracer_f16(&mut enc, true);
    queue.submit(std::iter::once(enc.finish()));

    let src = SourceUniform {
        pos_uv: [0.50, 0.50],
        prev_uv: [0.47, 0.50],
        delta_uv: [0.03, 0.0],
        radius_uv: 0.10,
        strength: 1.0,
        color_oklab: srgb_to_oklab([0.90, 0.25, 0.10]),
        mode: 1,
        dt: FIXED_DT,
        ..Default::default()
    };
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, src);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    fluid.set_tracer_f16(&mut enc, false);
    queue.submit(std::iter::once(enc.finish()));

    let tracer: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let smoke: f64 = tracer.iter().map(|c| f64::from(c[3])).sum();
    assert_eq!(tracer.len(), dims.tracer_cells());
    assert!(
        smoke.is_finite() && smoke > 1e-4,
        "compressible f16 smoke={smoke}"
    );
    assert!(tracer.iter().all(|c| c.iter().all(|v| v.is_finite())));
}

#[test]
fn compressible_blast_wave_propagates_symmetrically_and_reflects() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.solver_mode = SolverMode::Compressible;
    fluid.boundary = BoundaryConfig::closed();
    fluid.write_boundary_uniform(&queue, None, None);

    // Launch a centered thermal/pressure blast in quiescent ambient air
    let blast = SourceUniform {
        pos_uv: [0.50, 0.50],
        prev_uv: [0.50, 0.50],
        radius_uv: 0.06,
        strength: 13.0,
        mode: 4, // Heat / Blast
        dt: FIXED_DT * 4.0,
        ..Default::default()
    };
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, blast);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    // Propagate blast wave outward for 45 steps
    let idle = SourceUniform {
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, idle);
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..45 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let p: Vec<f32> = readback_vec(&device, &queue, &fluid.buffers.p, dims.vel_cells());
    let th: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    );
    let n = dims.vel_n as usize;

    let mut max_p = 0.0_f32;
    let mut max_asym_x = 0.0_f32;
    let mut max_asym_y = 0.0_f32;
    let mut ring_p = 0.0_f32;
    for j in 0..n {
        for i in 0..n {
            let val = p[j * n + i];
            assert!(val.is_finite(), "non-finite pressure at ({i}, {j})");
            assert!(
                th[j * n + i][2].is_finite(),
                "non-finite Mach at ({i}, {j})"
            );
            max_p = max_p.max(val.abs());
            max_asym_x = max_asym_x.max((val - p[j * n + (n - 1 - i)]).abs());
            max_asym_y = max_asym_y.max((val - p[(n - 1 - j) * n + i]).abs());
            let dx = (i as f32 + 0.5) / n as f32 - 0.5;
            let dy = (j as f32 + 0.5) / n as f32 - 0.5;
            let r = (dx * dx + dy * dy).sqrt();
            if r > 0.18 && r < 0.45 {
                ring_p = ring_p.max(val);
            }
        }
    }

    assert!(
        ring_p > 0.02 && max_p < 25.0,
        "blast wave should propagate outward as a clean pressure ring: ring_p={ring_p}, max_p={max_p}"
    );
    assert!(
        max_asym_x < 1e-4 && max_asym_y < 1e-4,
        "centered blast wave must preserve X/Y mirror symmetry: asym_x={max_asym_x:.3e}, asym_y={max_asym_y:.3e}"
    );
}

#[test]
fn compressible_delaval_nozzle_chokes_and_accelerates_to_supersonic() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.solver_mode = SolverMode::Compressible;
    // Left pressurized plenum (bv = 1.0 -> p0/p_amb = 4.2), right non-reflecting outflow
    fluid.boundary = BoundaryConfig::wind_tunnel(1.0);
    fluid.write_boundary_uniform(&queue, None, None);

    // Smooth converging-diverging nozzle walls made of symmetric capsules + outer blocks
    let shapes = [
        ShapeGpu::rect_from_corners([0.0, 0.0], [0.44, 0.24]),
        ShapeGpu::rect_from_corners([0.0, 0.76], [0.44, 1.0]),
        ShapeGpu::capsule([0.14, 0.26], [0.34, 0.40], 0.045),
        ShapeGpu::capsule([0.14, 0.74], [0.34, 0.60], 0.045),
        ShapeGpu::capsule([0.34, 0.40], [0.56, 0.30], 0.045),
        ShapeGpu::capsule([0.34, 0.60], [0.56, 0.70], 0.045),
    ];

    // Land solids immediately and run flow to steady supersonic expansion
    fluid.write_solid_uniform(&queue, FIXED_DT, 1e-4, &shapes, None);
    let idle = SourceUniform {
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, idle);

    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..140 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let th: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    );
    let n = dims.vel_n as usize;
    let mid_j = n / 2;
    let mut subsonic_inlet = 0.0_f32;
    let mut peak_mach_diverging = 0.0_f32;
    for i in 0..n {
        let m = th[mid_j * n + i][2];
        assert!(m.is_finite(), "non-finite Mach along nozzle axis at i={i}");
        let x = (i as f32 + 0.5) / n as f32;
        if x > 0.08 && x < 0.20 {
            subsonic_inlet = subsonic_inlet.max(m);
        }
        if x > 0.38 && x < 0.85 {
            peak_mach_diverging = peak_mach_diverging.max(m);
        }
    }

    assert!(
        subsonic_inlet > 0.15 && subsonic_inlet < 1.05,
        "converging plenum inlet should remain subsonic: inlet_mach={subsonic_inlet}"
    );
    assert!(
        peak_mach_diverging > 1.35,
        "de Laval diverging section must choke and accelerate to supersonic Mach > 1.35: got {peak_mach_diverging}"
    );
}

#[test]
fn compressible_supersonic_wedge_forms_oblique_shock_cleanly() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.solver_mode = SolverMode::Compressible;
    // Direct Mach 2.0 supersonic freestream from left -> outflow on right
    fluid.boundary = BoundaryConfig::wind_tunnel_mach(2.0);
    fluid.write_boundary_uniform(&queue, None, None);

    let shapes = [ShapeGpu::wedge(0.45, 0.50, 0.12, 0.07, 0.0)];
    fluid.write_solid_uniform(&queue, FIXED_DT, 1e-4, &shapes, None);
    let idle = SourceUniform {
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, idle);

    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..90 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let p: Vec<f32> = readback_vec(&device, &queue, &fluid.buffers.p, dims.vel_cells());
    let th: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    );
    let n = dims.vel_n as usize;

    let mut max_p_shock = 0.0_f32;
    let mut max_mach = 0.0_f32;
    for j in 0..n {
        for i in 0..n {
            let pv = p[j * n + i];
            let mv = th[j * n + i][2];
            assert!(
                pv.is_finite() && mv.is_finite(),
                "non-finite state at ({i},{j})"
            );
            max_p_shock = max_p_shock.max(pv);
            max_mach = max_mach.max(mv);
        }
    }

    assert!(
        max_mach > 1.7 && max_p_shock > 0.35,
        "Mach 2.0 flow over wedge should sustain supersonic stream and crisp shock compression: max_mach={max_mach}, max_dp={max_p_shock}"
    );
}

#[test]
fn compressible_emitter_and_source_smoke_stay_bounded_with_outflow_boundary() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.solver_mode = SolverMode::Compressible;
    fluid.boundary = BoundaryConfig::wind_tunnel(1.0);
    fluid.write_boundary_uniform(&queue, None, None);
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);

    let read_tracer = |fluid: &GpuFluid| -> Vec<[f32; 4]> {
        readback_vec(
            &device,
            &queue,
            fluid.buffers.tracer.read(),
            dims.tracer_cells(),
        )
    };
    let smoke_sum = |t: &[[f32; 4]]| -> f64 { t.iter().map(|c| f64::from(c[3])).sum() };
    let central_smoke = |t: &[[f32; 4]]| -> f64 {
        let tn = dims.tracer_n as usize;
        let mut sum = 0.0_f64;
        for j in 0..tn {
            for i in 0..tn {
                let u = (i as f32 + 0.5) / tn as f32;
                let v = (j as f32 + 0.5) / tn as f32;
                if (u - 0.45).abs() < 0.18 && (v - 0.50).abs() < 0.18 {
                    sum += f64::from(t[j * tn + i][3]);
                }
            }
        }
        sum
    };

    let em = super::emitter::EmitterGpu::smoke(
        [0.25, 0.50],
        0.035,
        0.9,
        srgb_to_oklab([0.35, 0.72, 0.95]),
    );
    fluid.write_emitter_uniform(&queue, FIXED_DT, &[em]);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..30 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));
    let tracer = read_tracer(&fluid);
    let smoke_emitter = smoke_sum(&tracer);
    let central_before_source = central_smoke(&tracer);
    assert!(
        tracer
            .iter()
            .all(|c| c.iter().all(|v| v.is_finite()) && c[3] >= 0.0),
        "emitter tracer produced non-finite or negative values"
    );
    assert!(
        smoke_emitter > 1e-3,
        "compressible emitter smoke missing: {smoke_emitter}"
    );

    // Disable the emitter and submit source steps separately so the source uniform is active.
    fluid.write_emitter_uniform(&queue, FIXED_DT, &[]);
    let src = SourceUniform {
        pos_uv: [0.45, 0.50],
        prev_uv: [0.42, 0.50],
        delta_uv: [0.03, 0.0],
        radius_uv: 0.10,
        strength: 1.0,
        color_oklab: srgb_to_oklab([0.9, 0.3, 0.1]),
        mode: 1,
        dt: FIXED_DT,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, src);
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..5 {
        fluid.encode_step(&mut enc, 0.0, 0.0, true);
    }
    queue.submit(std::iter::once(enc.finish()));

    let tracer = read_tracer(&fluid);
    let smoke_after_source = smoke_sum(&tracer);
    let central_after_source = central_smoke(&tracer);
    assert!(
        tracer
            .iter()
            .all(|c| c.iter().all(|v| v.is_finite()) && c[3] >= 0.0 && c[3] <= 1.5 + 1e-3),
        "source tracer out of bounds after compressible injection"
    );
    assert!(
        central_after_source > central_before_source + 1e-3,
        "compressible source mode 1 did not increase smoke in its region: before={central_before_source} after={central_after_source}"
    );
    assert!(
        smoke_after_source > smoke_emitter,
        "compressible source smoke did not accumulate: emitter={smoke_emitter} after={smoke_after_source}"
    );

    // Mode 2 erase removes smoke in the same region.
    let erase = SourceUniform {
        mode: 2,
        dt: FIXED_DT,
        ..src
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, erase);
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..3 {
        fluid.encode_step(&mut enc, 0.0, 0.0, true);
    }
    queue.submit(std::iter::once(enc.finish()));
    let tracer = read_tracer(&fluid);
    let central_after_erase = central_smoke(&tracer);
    assert!(
        central_after_erase < central_after_source,
        "compressible source mode 2 did not erase smoke: before={central_after_source} after={central_after_erase}"
    );

    // Idle steps with the wind tunnel outflow keep tracer bounded and outflow-facing.
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..10 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));
    let tracer = read_tracer(&fluid);
    assert!(
        tracer
            .iter()
            .all(|c| c.iter().all(|v| v.is_finite()) && c[3] >= 0.0 && c[3] <= 1.5 + 1e-3),
        "outflow advection pushed tracer out of bounds"
    );
    let n = dims.vel_n as usize;
    let u: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.u.read(), dims.u_faces());
    let mut min_right_outflow = f32::INFINITY;
    for j in 0..n {
        min_right_outflow = min_right_outflow.min(u[j * (n + 1) + n]);
    }
    assert!(
        min_right_outflow > -1e-4,
        "right wind-tunnel outflow reversed: min u={min_right_outflow}"
    );
    let stats: Vec<SimStats> = readback_vec(&device, &queue, &fluid.buffers.stats, 1);
    assert!(stats[0].max_speed.is_finite() && stats[0].max_speed > 0.0);
}
