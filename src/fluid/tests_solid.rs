use super::tests::{create_headless_device, readback_vec};
use super::*;
use crate::config::FIXED_DT;
use crate::fluid::fields::{FULL_SOLID, GridDims, SourceUniform, srgb_to_oklab};
use crate::fluid::solid::ShapeGpu;

#[test]
fn soft_solid_transitions_monotonically_and_zeros_interior_velocity() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);

    // Give the fluid an initial horizontal push across the center
    let push = SourceUniform {
        pos_uv: [0.55, 0.50],
        prev_uv: [0.45, 0.50],
        delta_uv: [0.10, 0.0],
        radius_uv: 0.14,
        strength: 1.0,
        mode: 3,
        dt: FIXED_DT,
        ..Default::default()
    };
    fluid.write_solid_uniform(&queue, 0.08, &[], None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, push);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    // Place a circle obstacle right in the center (tau_land = 0.08s => ~10 steps at 1/120s)
    let shapes = [ShapeGpu::circle(0.50, 0.50, 0.12)];
    let idle = SourceUniform {
        ..Default::default()
    };
    let center_idx = 32 * 64 + 32;
    let mut prev_s = 0.0_f32;

    for step in 0..14 {
        fluid.write_solid_uniform(&queue, 0.08, &shapes, None);
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, idle);
        let mut enc = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
        queue.submit(std::iter::once(enc.finish()));

        let s_buf: Vec<f32> = readback_vec(
            &device,
            &queue,
            &fluid.buffers.solid_fraction,
            dims.vel_cells(),
        );
        let cur_s = s_buf[center_idx];
        assert!(
            cur_s >= prev_s - 1e-6,
            "solid fraction failed monotonic rise at step {step}: prev={prev_s}, cur={cur_s}"
        );
        prev_s = cur_s;
    }

    assert!(
        prev_s >= 0.999,
        "solid center should reach 1.0 after 14 steps (117ms > 80ms), got {prev_s}"
    );

    let u: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.u.read(), dims.u_faces());
    let v: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.v.read(), dims.v_faces());
    let s_buf: Vec<f32> = readback_vec(
        &device,
        &queue,
        &fluid.buffers.solid_fraction,
        dims.vel_cells(),
    );
    let n = dims.vel_n as usize;
    let mut max_solid_vel = 0.0_f32;
    for j in 0..n {
        for i in 0..n {
            if s_buf[j * n + i] >= 0.98 {
                max_solid_vel = max_solid_vel
                    .max(u[j * (n + 1) + i].abs())
                    .max(u[j * (n + 1) + i + 1].abs())
                    .max(v[j * n + i].abs())
                    .max(v[(j + 1) * n + i].abs());
            }
        }
    }
    assert!(
        max_solid_vel < 1e-6,
        "full solid interior faces must have zero velocity, got max_solid_vel={max_solid_vel}"
    );
}

#[test]
fn deleting_soft_solid_returns_to_divergence_free_fluid() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.rbgs_iters = 160;

    let shapes = [ShapeGpu::rect_from_corners([0.38, 0.38], [0.62, 0.62])];
    let cyan = srgb_to_oklab([98.0 / 255.0, 234.0 / 255.0, 211.0 / 255.0]);
    let idle = SourceUniform {
        ..Default::default()
    };

    // Land solid completely (14 steps) and inject smoke around it
    for _ in 0..14 {
        fluid.write_solid_uniform(&queue, 0.08, &shapes, None);
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, idle);
        let mut enc = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
        queue.submit(std::iter::once(enc.finish()));
    }

    // Push fluid around left side of obstacle
    let push = SourceUniform {
        pos_uv: [0.28, 0.50],
        prev_uv: [0.22, 0.50],
        delta_uv: [0.06, 0.0],
        radius_uv: 0.08,
        strength: 0.9,
        color_oklab: cyan,
        mode: 1,
        dt: FIXED_DT * 3.0,
        ..Default::default()
    };
    fluid.write_solid_uniform(&queue, 0.08, &shapes, None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, push);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    // Delete obstacle -> verify s monotonically drops 1 -> 0
    let center_idx = 32 * 64 + 32;
    let mut prev_s = 1.0_f32;
    for step in 0..14 {
        fluid.write_solid_uniform(&queue, 0.08, &[], None);
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, idle);
        let mut enc = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
        queue.submit(std::iter::once(enc.finish()));

        let s_buf: Vec<f32> = readback_vec(
            &device,
            &queue,
            &fluid.buffers.solid_fraction,
            dims.vel_cells(),
        );
        let cur_s = s_buf[center_idx];
        assert!(
            cur_s <= prev_s + 1e-6,
            "solid fraction failed monotonic release at step {step}: prev={prev_s}, cur={cur_s}"
        );
        prev_s = cur_s;
    }

    assert!(
        prev_s <= 1e-5,
        "deleted solid should fully return to 0.0, got {prev_s}"
    );

    // Check post-delete divergence across entire domain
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
            assert!(
                d.is_finite(),
                "NaN/Inf divergence after solid delete at ({i}, {j})"
            );
            max_div = max_div.max(d.abs());
        }
    }
    assert!(
        max_div < 0.05,
        "divergence too high after solid deletion: max_div={max_div}"
    );
}

#[test]
fn moving_soft_solid_stirs_surrounding_gas_and_stays_divergence_free() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    let idle = SourceUniform {
        ..Default::default()
    };

    // Drag a circle rightward across the middle of a quiescent box at vx = +1.2 u/s.
    let mut circle = ShapeGpu::circle(0.35, 0.50, 0.08);
    let drag_vx = 1.2_f32;
    circle.set_velocity([drag_vx, 0.0]);

    for _ in 0..16 {
        let c = circle.center();
        circle.set_center([c[0] + drag_vx * FIXED_DT, c[1]]);
        fluid.write_solid_uniform(&queue, 0.04, &[circle], None);
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, idle);
        let mut enc = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
        queue.submit(std::iter::once(enc.finish()));
    }

    let u: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.u.read(), dims.u_faces());
    let v: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.v.read(), dims.v_faces());
    let s: Vec<f32> = readback_vec(
        &device,
        &queue,
        &fluid.buffers.solid_fraction,
        dims.vel_cells(),
    );
    let n = dims.vel_n as usize;
    let dx = dims.dx();

    let mut max_speed = 0.0_f32;
    let mut max_div = 0.0_f32;
    for j in 0..n {
        for i in 0..n {
            if s[j * n + i] >= 0.98 {
                continue;
            }
            let uc = 0.5 * (u[j * (n + 1) + i] + u[j * (n + 1) + i + 1]);
            let vc = 0.5 * (v[j * n + i] + v[(j + 1) * n + i]);
            max_speed = max_speed.max((uc * uc + vc * vc).sqrt());
            let d = ((u[j * (n + 1) + i + 1] - u[j * (n + 1) + i])
                + (v[(j + 1) * n + i] - v[j * n + i]))
                / dx;
            assert!(d.is_finite(), "non-finite divergence at ({i}, {j})");
            max_div = max_div.max(d.abs());
        }
    }

    assert!(
        max_speed > 0.20,
        "dragging a soft solid should visibly stir surrounding gas: max_speed={max_speed}"
    );
    assert!(
        max_div < 0.05,
        "moving soft solid must remain divergence-free: max_div={max_div}"
    );
}

#[test]
fn rotated_capsule_wedge_and_airfoil_gpu_sdf_matches_cpu() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let dx = dims.dx();
    let shapes = [
        ShapeGpu::capsule([0.30, 0.30], [0.70, 0.60], 0.045),
        ShapeGpu::wedge(0.50, 0.50, 0.24, 0.11, 0.60),
        ShapeGpu::airfoil(0.50, 0.50, 0.24, 0.055, -0.45),
    ];
    let idle = SourceUniform::default();
    for shape in shapes {
        assert!(
            shape.angle_deg().abs() > 15.0,
            "fixture must exercise non-zero rotation, got {}",
            shape.angle_deg()
        );
        let mut fluid = GpuFluid::new(&device, dims);
        for _ in 0..8 {
            fluid.write_solid_uniform(&queue, 0.02, &[shape], None);
            fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, idle);
            let mut enc = device.create_command_encoder(&Default::default());
            fluid.encode_step(&mut enc, 0.0, 0.0, false);
            queue.submit(std::iter::once(enc.finish()));
        }
        let landed: Vec<f32> = readback_vec(
            &device,
            &queue,
            &fluid.buffers.solid_fraction,
            dims.vel_cells(),
        );
        let n = dims.vel_n as usize;
        let denom = 1.3 * dx;
        let mut max_err = 0.0_f32;
        let mut full_cells = 0usize;
        let mut zero_cells = 0usize;
        for j in 0..n {
            for i in 0..n {
                let p = [(i as f32 + 0.5) * dx, (j as f32 + 0.5) * dx];
                let sdf = shape.signed_distance(p);
                let expected = (0.5 - sdf / denom).clamp(0.0, 1.0);
                let actual = landed[j * n + i];
                max_err = max_err.max((actual - expected).abs());
                if expected >= 0.99 {
                    full_cells += 1;
                    assert!(
                        actual >= FULL_SOLID,
                        "GPU solid fraction {actual} below FULL_SOLID for {} at ({i},{j}), expected {expected}",
                        shape.label()
                    );
                }
                if expected <= 1e-4 {
                    zero_cells += 1;
                    assert!(
                        actual <= 1e-4,
                        "GPU solid fraction {actual} leaked outside {} at ({i},{j})",
                        shape.label()
                    );
                }
            }
        }
        assert!(
            full_cells > 20,
            "{} fixture too small: {full_cells}",
            shape.label()
        );
        assert!(zero_cells > n * n / 2);
        assert!(
            max_err < 0.01,
            "rotated {} GPU/CPU SDF mismatch: max_err={max_err}",
            shape.label()
        );
    }
}

#[test]
fn moving_rigid_shape_tracks_sdf_without_soft_landing_lag() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);

    let mut moving = ShapeGpu::circle(0.50, 0.50, 0.12);
    moving.set_motion(crate::fluid::solid::SolidMotion::Free);
    moving.set_velocity([0.5, 0.0]);
    let static_shape = ShapeGpu::circle(0.25, 0.25, 0.12);
    let shapes = [moving, static_shape];
    let center_idx = 32 * 64 + 32;
    let static_center_idx = 16 * 64 + 16;

    fluid.write_solid_uniform(&queue, 0.08, &shapes, None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, false);
    queue.submit(std::iter::once(enc.finish()));

    let s_buf: Vec<f32> = readback_vec(
        &device,
        &queue,
        &fluid.buffers.solid_fraction,
        dims.vel_cells(),
    );
    assert!(
        s_buf[center_idx] >= 0.999,
        "moving rigid shape must match its SDF immediately, got s={}",
        s_buf[center_idx]
    );
    assert!(
        s_buf[static_center_idx] < 0.5,
        "static shape should keep soft landing progression, got s={}",
        s_buf[static_center_idx]
    );

    // Resting Pinned/Free shapes (zero linear/angular velocity, e.g. angle edit or fresh placement)
    // still track the SDF immediately because motion mode, not velocity, defines a rigid body.
    let mut resting_pinned = ShapeGpu::circle(0.50, 0.50, 0.12);
    resting_pinned.set_motion(crate::fluid::solid::SolidMotion::Pinned);
    resting_pinned.set_angle_deg(30.0);
    let shapes = [resting_pinned, static_shape];
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.write_solid_uniform(&queue, 0.08, &shapes, None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, false);
    queue.submit(std::iter::once(enc.finish()));
    let s_buf: Vec<f32> = readback_vec(
        &device,
        &queue,
        &fluid.buffers.solid_fraction,
        dims.vel_cells(),
    );
    assert!(
        s_buf[center_idx] >= 0.999,
        "resting dynamic rigid shape must not soft-land, got s={}",
        s_buf[center_idx]
    );
    assert!(
        s_buf[static_center_idx] < 0.5,
        "static shape should still be soft-landing, got s={}",
        s_buf[static_center_idx]
    );
}

#[test]
fn moving_rigid_shape_tracks_sdf_immediately_in_compressible_mode() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.solver_mode = crate::config::SolverMode::Compressible;
    fluid.boundary = super::boundary::BoundaryConfig::open_all();
    fluid.write_boundary_uniform(&queue, None, None);

    let mut moving = ShapeGpu::circle(0.50, 0.50, 0.12);
    moving.set_motion(crate::fluid::solid::SolidMotion::Free);
    moving.set_velocity([0.4, 0.0]);
    let shapes = [moving];
    fluid.write_solid_uniform(&queue, 0.08, &shapes, None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, false);
    queue.submit(std::iter::once(enc.finish()));

    let s_buf: Vec<f32> = readback_vec(
        &device,
        &queue,
        &fluid.buffers.solid_fraction,
        dims.vel_cells(),
    );
    let center_idx = 32 * 64 + 32;
    assert!(
        s_buf[center_idx] >= 0.999,
        "compressible moving rigid shape must match SDF immediately, got s={}",
        s_buf[center_idx]
    );
}
