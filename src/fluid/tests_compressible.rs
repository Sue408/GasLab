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

#[test]
fn reactive_euler_detonation_wave_ignites_to_supersonic_and_consumes_fuel() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.solver_mode = SolverMode::Compressible;
    fluid.boundary = BoundaryConfig::open_muzzle();
    fluid.write_boundary_uniform(&queue, None, None);
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);

    // Paint a wide premixed fuel strip across the center of the chamber using mode 7.
    let fuel_paint = SourceUniform {
        pos_uv: [0.78, 0.50],
        prev_uv: [0.16, 0.50],
        delta_uv: [0.0, 0.0],
        radius_uv: 0.14,
        strength: 1.5,
        mode: 7,
        dt: FIXED_DT,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, fuel_paint);
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..8 {
        fluid.encode_step(&mut enc, 0.0, 0.0, true);
    }
    queue.submit(std::iter::once(enc.finish()));

    let sp_before: Vec<[f32; 2]> = fluid.unpack_compressible_visible(&readback_vec::<[f32; 2]>(
        &device,
        &queue,
        fluid.compressible.species.read(),
        fluid.compressible_total_cells(),
    ));
    let fuel_before: f64 = sp_before.iter().map(|s| f64::from(s[0])).sum();
    assert!(
        fuel_before > 50.0,
        "fuel strip must be deposited: fuel_before={fuel_before}"
    );

    // Ignite the left end with a spark (mode 8) and let the detonation wave propagate rightward.
    let spark = SourceUniform {
        pos_uv: [0.18, 0.50],
        prev_uv: [0.18, 0.50],
        delta_uv: [0.0, 0.0],
        radius_uv: 0.06,
        strength: 1.0,
        mode: 8,
        dt: FIXED_DT,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, spark);
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..4 {
        fluid.encode_step(&mut enc, 0.0, 0.0, true);
    }
    queue.submit(std::iter::once(enc.finish()));

    // Mid-flight sample (step 20): detonation wave is actively roaring through the fuel strip.
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..20 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let th_mid: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    );
    let u_mid: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.u.read(), dims.u_faces());
    let mid_t_rel = th_mid.iter().fold(0.0_f32, |m, c| m.max(c[0]));
    let mid_burn = th_mid.iter().fold(0.0_f32, |m, c| m.max(c[3]));
    let mid_max_u = u_mid.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
    assert!(
        mid_t_rel.is_finite() && mid_burn.is_finite() && mid_max_u.is_finite(),
        "mid-flight detonation fields must stay finite"
    );
    // Particle velocity u_p > 0.9 c0 corresponds to a supersonic detonation shock speed > Ma 2.0.
    assert!(
        mid_t_rel > 2.8 && mid_burn > 0.5 && mid_max_u > 0.90,
        "sparked fuel must sustain an active hot supersonic detonation front: t_rel={mid_t_rel:.2}, burn={mid_burn:.2}, max_u={mid_max_u:.2} c0"
    );

    // Continue another 40 steps so the self-sustaining wave finishes sweeping across the strip.
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..40 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let sp_after: Vec<[f32; 2]> = fluid.unpack_compressible_visible(&readback_vec::<[f32; 2]>(
        &device,
        &queue,
        fluid.compressible.species.read(),
        fluid.compressible_total_cells(),
    ));
    let fuel_after: f64 = sp_after.iter().map(|s| f64::from(s[0])).sum();
    assert!(
        fuel_after.is_finite() && fuel_after < fuel_before * 0.45,
        "self-sustaining detonation must sweep & consume most of the fuel strip: before={fuel_before:.1}, after={fuel_after:.1}"
    );
}

#[test]
fn rocket_engine_preset_sustains_hot_supersonic_mach_diamond_exhaust() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    let mut sim = crate::config::SimConfig::default();
    let mut scene = crate::scene::SceneObjects::default();

    let mut enc = device.create_command_encoder(&Default::default());
    crate::presets::PresetId::RocketEngine
        .build()
        .apply(&mut sim, &mut fluid, &mut scene, &mut enc);
    queue.submit(std::iter::once(enc.finish()));
    fluid.write_boundary_uniform(&queue, None, None);
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &scene.shapes, None);
    fluid.write_emitter_uniform(&queue, FIXED_DT, &scene.emitters);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());

    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..90 {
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
    // Measure supersonic exhaust plume downstream of the nozzle exit (x > 0.50).
    let mut exhaust_max_mach = 0.0_f32;
    let mut exhaust_max_t_rel = 0.0_f32;
    for j in 0..n {
        for i in (n / 2)..n {
            let c = th[j * n + i];
            exhaust_max_mach = exhaust_max_mach.max(c[2]);
            exhaust_max_t_rel = exhaust_max_t_rel.max(c[0]);
        }
    }
    assert!(
        exhaust_max_mach > 1.35 && exhaust_max_t_rel > 1.4,
        "Rocket Exhaust preset must sustain a hot supersonic plume downstream of exit: Ma={exhaust_max_mach:.2}, t_rel={exhaust_max_t_rel:.2}"
    );
}

#[test]
fn compressible_outflow_absorbs_incident_shockwave_without_strong_reflection() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);

    let run_blast = |right_open: bool| -> (f32, f32) {
        let mut fluid = GpuFluid::new(&device, dims);
        fluid.solver_mode = SolverMode::Compressible;
        fluid.boundary = if right_open {
            let mut b = BoundaryConfig::closed();
            b.paint_span(
                crate::fluid::boundary::BoundaryEdge::Right,
                0,
                64,
                crate::fluid::boundary::BoundaryKind::Outflow,
                0.0,
                None,
            );
            b
        } else {
            BoundaryConfig::closed()
        };
        fluid.write_boundary_uniform(&queue, None, None);
        fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);

        // Launch a clean planar shockwave from x = 0.68 toward the Right edge (x = 1.0).
        let blast = SourceUniform {
            pos_uv: [0.68, 1.0],
            prev_uv: [0.68, 0.0],
            delta_uv: [0.0, 0.0],
            radius_uv: 0.055,
            strength: 2.4,
            mode: 4,
            dt: FIXED_DT,
            ..Default::default()
        };
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, blast);
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..5 {
            fluid.encode_step(&mut enc, 0.0, 0.0, true);
        }
        queue.submit(std::iter::once(enc.finish()));

        // Let the planar shock hit x = 1.0 (~60 steps) and reflect back into x in [0.75, 0.98] (~95 steps).
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..95 {
            fluid.encode_step(&mut enc, 0.0, 0.0, false);
        }
        queue.submit(std::iter::once(enc.finish()));

        let p: Vec<f32> = readback_vec(&device, &queue, &fluid.buffers.p, dims.vel_cells());
        let n = dims.vel_n as usize;
        let row = n / 2;
        let mut peak_pos_p = 0.0_f32;
        let mut peak_abs_p = 0.0_f32;
        for i in ((n * 75) / 100)..((n * 98) / 100) {
            peak_pos_p = peak_pos_p.max(p[row * n + i]);
            peak_abs_p = peak_abs_p.max(p[row * n + i].abs());
        }
        (peak_pos_p, peak_abs_p)
    };

    let (wall_pos, wall_abs) = run_blast(false);
    let (open_pos, open_abs) = run_blast(true);
    assert!(
        wall_pos > 0.10,
        "closed wall baseline must produce a strong reflected compression shock: wall_pos={wall_pos:.4}"
    );
    assert!(
        open_abs < wall_abs * 0.06 && open_pos < wall_pos * 0.04,
        "far-field stretched sponge outflow must absorb incident planar shocks nearly completely: open=({open_pos:.4}, {open_abs:.4}), wall=({wall_pos:.4}, {wall_abs:.4})"
    );
}

#[test]
fn compressible_farfield_sponge_absorbs_oblique_2d_blast_across_all_open_edges() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);

    let run_2d_blast = |all_open: bool| -> f32 {
        let mut fluid = GpuFluid::new(&device, dims);
        fluid.solver_mode = SolverMode::Compressible;
        fluid.boundary = if all_open {
            let mut b = BoundaryConfig::closed();
            for edge in crate::fluid::boundary::BoundaryEdge::ALL {
                b.paint_span(
                    edge,
                    0,
                    64,
                    crate::fluid::boundary::BoundaryKind::Outflow,
                    0.0,
                    None,
                );
            }
            b
        } else {
            BoundaryConfig::closed()
        };
        fluid.write_boundary_uniform(&queue, None, None);
        fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);

        // Off-center 2D circular blast so waves strike Top, Bottom, Left, Right, and corners
        // at a full spectrum of oblique incidence angles.
        let blast = SourceUniform {
            pos_uv: [0.58, 0.42],
            prev_uv: [0.58, 0.42],
            delta_uv: [0.0, 0.0],
            radius_uv: 0.065,
            strength: 6.5,
            mode: 4,
            dt: FIXED_DT * 3.0,
            ..Default::default()
        };
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, blast);
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..3 {
            fluid.encode_step(&mut enc, 0.0, 0.0, true);
        }
        queue.submit(std::iter::once(enc.finish()));

        // Wait 260 steps (t ≈ 1.10 > 0.82 max corner distance): blast crosses all 4 borders
        // and corners, while in a closed box it bounces strongly back across the chamber.
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..260 {
            fluid.encode_step(&mut enc, 0.0, 0.0, false);
        }
        queue.submit(std::iter::once(enc.finish()));

        let p: Vec<f32> = readback_vec(&device, &queue, &fluid.buffers.p, dims.vel_cells());
        p.iter().fold(0.0_f32, |m, &v| m.max(v.abs()))
    };

    let wall_peak = run_2d_blast(false);
    let open_peak = run_2d_blast(true);
    assert!(
        wall_peak > 0.06,
        "closed box baseline should retain strong reflected waves: wall_peak={wall_peak:.4}"
    );
    assert!(
        open_peak < wall_peak * 0.08,
        "all-open far-field stretched sponge must absorb oblique 2D shocks & corner waves cleanly: open_peak={open_peak:.4}, wall_peak={wall_peak:.4} (ratio={:.3})",
        open_peak / wall_peak
    );
}

#[test]
fn delaval_nozzle_preset_stays_stable_with_clean_supersonic_core_over_long_run() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    let mut sim = crate::config::SimConfig::default();
    let mut scene = crate::scene::SceneObjects::default();

    let mut enc = device.create_command_encoder(&Default::default());
    crate::presets::PresetId::DeLavalNozzle
        .build()
        .apply(&mut sim, &mut fluid, &mut scene, &mut enc);
    queue.submit(std::iter::once(enc.finish()));
    fluid.write_boundary_uniform(&queue, None, None);
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &scene.shapes, None);
    fluid.write_emitter_uniform(&queue, FIXED_DT, &scene.emitters);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());

    // Long run (260 steps) to catch any outflow backflow runaway or pressure drift.
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..260 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let th: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    );
    let p: Vec<f32> = readback_vec(&device, &queue, &fluid.buffers.p, dims.vel_cells());
    let u: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.u.read(), dims.u_faces());
    let n = dims.vel_n as usize;
    let mid_j = n / 2;

    let mut core_max_mach = 0.0_f32;
    for i in (n / 2)..(n - 2) {
        core_max_mach = core_max_mach.max(th[mid_j * n + i][2]);
    }
    let mut min_right_u = f32::INFINITY;
    for j in 0..n {
        min_right_u = min_right_u.min(u[j * (n + 1) + n]);
    }
    let max_p_abs = p.iter().fold(0.0_f32, |m, &v| m.max(v));
    // Plenum p0/p_amb = 1 + 3.2 * 1.18^2 = 5.46 => max gauge pressure ~4.46 * P_AMB = 3.18.
    assert!(
        core_max_mach > 1.55,
        "de Laval preset must sustain a clean supersonic centerline jet over 260 steps: Ma={core_max_mach:.2}"
    );
    assert!(
        min_right_u > -0.20,
        "Right outflow must not develop runaway reverse backflow: min_right_u={min_right_u:.3}"
    );
    assert!(
        max_p_abs < 4.0,
        "Cold de Laval pressure must not drift above plenum stagnation pressure: max_p={max_p_abs:.2}"
    );
}
