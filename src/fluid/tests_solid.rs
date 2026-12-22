use super::tests::{create_headless_device, readback_vec};
use super::*;
use crate::config::FIXED_DT;
use crate::fluid::fields::{GridDims, SourceUniform, srgb_to_oklab};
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
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.08, &[], None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, push);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    // Place a circle obstacle right in the center (tau_land = 0.08s => ~10 steps at 1/120s)
    let shapes = [ShapeGpu::circle(0.50, 0.50, 0.12)];
    let idle = SourceUniform {
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    let center_idx = 32 * 64 + 32;
    let mut prev_s = 0.0_f32;

    for step in 0..14 {
        fluid.write_solid_uniform(&queue, FIXED_DT, 0.08, &shapes, None);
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
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };

    // Land solid completely (14 steps) and inject smoke around it
    for _ in 0..14 {
        fluid.write_solid_uniform(&queue, FIXED_DT, 0.08, &shapes, None);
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
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.08, &shapes, None);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, push);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    // Delete obstacle -> verify s monotonically drops 1 -> 0
    let center_idx = 32 * 64 + 32;
    let mut prev_s = 1.0_f32;
    for step in 0..14 {
        fluid.write_solid_uniform(&queue, FIXED_DT, 0.08, &[], None);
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
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };

    // Drag a circle rightward across the middle of a quiescent box at vx = +1.2 u/s.
    let mut circle = ShapeGpu::circle(0.35, 0.50, 0.08);
    let drag_vx = 1.2_f32;
    circle.set_velocity([drag_vx, 0.0]);

    for _ in 0..16 {
        let c = circle.center();
        circle.set_center([c[0] + drag_vx * FIXED_DT, c[1]]);
        fluid.write_solid_uniform(&queue, FIXED_DT, 0.04, &[circle], None);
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
