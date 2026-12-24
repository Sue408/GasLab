//! Wall-Neumann pressure projection analytical validation case.

use std::f64::consts::PI;

use crate::config::{FIXED_DT, PressureSolverKind};
use crate::fluid::GpuFluid;
use crate::fluid::boundary::BoundaryConfig;
use crate::fluid::fields::{GridDims, SourceUniform};

use super::fields::{read_pressure, read_u, read_v, reset_fluid, upload};
use super::metrics::{face_divergence, norms};

#[derive(Debug, Clone)]
pub struct WallProjectionResult {
    pub n: u32,
    pub vcycles: u32,
    pub pre_div_max: f32,
    pub pre_div_rms: f64,
    pub post_div_max: f32,
    pub post_div_rms: f64,
    pub vel_res_max: f32,
    pub vel_res_rms: f64,
    pub wall_normal_max: f32,
    pub shader_grad_gap: f32,
    pub pressure_rel_l2: f64,
    pub pressure_linf: f64,
}

pub fn run_wall_projection(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    n: u32,
    vcycles: u32,
) -> WallProjectionResult {
    let nu = n as usize;
    let dims = GridDims::new(n, n);
    let mut fluid = GpuFluid::new(device, dims);
    fluid.pressure_solver = PressureSolverKind::Multigrid;
    fluid.set_mg_vcycles(vcycles);
    fluid.boundary = BoundaryConfig::closed();
    reset_fluid(device, queue, &mut fluid);
    fluid.write_boundary_uniform(queue, None, None);
    fluid.write_solid_uniform(queue, FIXED_DT, 0.02, &[], None);

    let dx = 1.0 / nu as f64;
    let phi = |i: usize, j: usize| {
        let x = (i as f64 + 0.5) * dx;
        let y = (j as f64 + 0.5) * dx;
        (PI * x).cos() * (PI * y).cos()
    };
    let mut u0 = vec![0.0_f32; dims.u_faces()];
    for j in 0..nu {
        for i in 1..nu {
            u0[j * (nu + 1) + i] = ((phi(i, j) - phi(i - 1, j)) / dx) as f32;
        }
    }
    let mut v0 = vec![0.0_f32; dims.v_faces()];
    for j in 1..nu {
        for i in 0..nu {
            v0[j * nu + i] = ((phi(i, j) - phi(i, j - 1)) / dx) as f32;
        }
    }
    upload(queue, fluid.buffers.u.read(), &u0);
    upload(queue, fluid.buffers.v.read(), &v0);
    let pre = face_divergence(&u0, &v0, nu);

    fluid.write_step_uniforms(queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_projection_only(&mut enc);
    queue.submit(std::iter::once(enc.finish()));
    super::fields::wait(device);

    let u = read_u(device, queue, &fluid);
    let v = read_v(device, queue, &fluid);
    let p = read_pressure(device, queue, &fluid);
    let post = face_divergence(&u, &v, nu);

    let mut vel_max = 0.0_f32;
    let mut vel_sq = 0.0_f64;
    let mut wall_normal_max = 0.0_f32;
    for j in 0..nu {
        for i in 0..=nu {
            let val = u[j * (nu + 1) + i];
            vel_max = vel_max.max(val.abs());
            vel_sq += f64::from(val) * f64::from(val);
            if i == 0 || i == nu {
                wall_normal_max = wall_normal_max.max(val.abs());
            }
        }
    }
    for j in 0..=nu {
        for i in 0..nu {
            let val = v[j * nu + i];
            vel_max = vel_max.max(val.abs());
            vel_sq += f64::from(val) * f64::from(val);
            if j == 0 || j == nu {
                wall_normal_max = wall_normal_max.max(val.abs());
            }
        }
    }
    let face_count = dims.u_faces() + dims.v_faces();
    let vel_rms = (vel_sq / face_count as f64).sqrt();

    // Re-apply the shader gradient formula from read-back pressure and check it reproduces the
    // written velocity: a small gap isolates residual pressure quantization from solve error.
    let scale = FIXED_DT / dims.dx();
    let mut shader_grad_gap = 0.0_f32;
    for j in 0..nu {
        for i in 0..=nu {
            let idx = j * (nu + 1) + i;
            let pred = if i == 0 || i == nu {
                0.0
            } else {
                u0[idx] - scale * (p[j * nu + i] - p[j * nu + i - 1])
            };
            shader_grad_gap = shader_grad_gap.max((u[idx] - pred).abs());
        }
    }
    for j in 0..=nu {
        for i in 0..nu {
            let idx = j * nu + i;
            let pred = if j == 0 || j == nu {
                0.0
            } else {
                v0[idx] - scale * (p[j * nu + i] - p[(j - 1) * nu + i])
            };
            shader_grad_gap = shader_grad_gap.max((v[idx] - pred).abs());
        }
    }

    let dt = f64::from(FIXED_DT);
    let mut expected = vec![0.0_f64; p.len()];
    let mut mean = 0.0_f64;
    for j in 0..nu {
        for i in 0..nu {
            expected[j * nu + i] = phi(i, j) / dt;
            mean += expected[j * nu + i];
        }
    }
    mean /= expected.len() as f64;
    let mut err = vec![0.0_f64; p.len()];
    let mut reference = vec![0.0_f64; p.len()];
    for idx in 0..p.len() {
        let pe = expected[idx] - mean;
        err[idx] = f64::from(p[idx]) - pe;
        reference[idx] = pe;
    }
    let p_norm = norms(&err, &reference);
    WallProjectionResult {
        n,
        vcycles,
        pre_div_max: pre.max,
        pre_div_rms: pre.rms,
        post_div_max: post.max,
        post_div_rms: post.rms,
        vel_res_max: vel_max,
        vel_res_rms: vel_rms,
        wall_normal_max,
        shader_grad_gap,
        pressure_rel_l2: p_norm.rel_l2,
        pressure_linf: p_norm.linf,
    }
}
