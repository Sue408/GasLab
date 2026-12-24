//! Incompressible analytical/standard validation cases.

use std::f64::consts::PI;

use crate::config::{FIXED_DT, PressureSolverKind};
use crate::fluid::GpuFluid;
use crate::fluid::boundary::{
    BoundaryConfig, BoundaryEdge, BoundaryKind, BoundaryPort, InflowMode,
};
use crate::fluid::fields::{GridDims, SourceUniform};
use crate::scales::Scales;

use super::analytic::{taylor_green_velocity, thermal_mode};
use super::fields::{
    read_temperature, read_tracer, read_u, read_v, reset_fluid, run_steps, upload,
};
use super::metrics::{face_divergence, norms, order};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgDtMode {
    Fixed,
    CflScaled,
}

impl TgDtMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fixed => "fixed 1/120",
            Self::CflScaled => "CFL 0.5 (dt=0.5*dx)",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TgResult {
    pub n: u32,
    pub mode: TgDtMode,
    pub dt: f32,
    pub steps: u32,
    pub total_time: f64,
    pub rel_l2: f64,
    pub linf: f64,
    pub ke_rel_drift: f64,
    pub div_init_max: f32,
    pub div_max: f32,
    pub div_rms: f64,
}

fn tg_streamfunction_faces(n: usize) -> (Vec<f32>, Vec<f32>) {
    let dx = 1.0 / n as f64;
    let psi =
        |i: usize, j: usize| (1.0 / PI) * (PI * i as f64 * dx).sin() * (PI * j as f64 * dx).sin();
    let mut u = vec![0.0_f32; (n + 1) * n];
    for j in 0..n {
        for i in 0..=n {
            u[j * (n + 1) + i] = ((psi(i, j + 1) - psi(i, j)) / dx) as f32;
        }
    }
    let mut v = vec![0.0_f32; n * (n + 1)];
    for j in 0..=n {
        for i in 0..n {
            v[j * n + i] = (-(psi(i + 1, j) - psi(i, j)) / dx) as f32;
        }
    }
    (u, v)
}

fn tg_cell_error(u: &[f32], v: &[f32], n: usize) -> (f64, f64, f64) {
    let nf = n as f64;
    let dx = 1.0 / nf;
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    let mut linf = 0.0_f64;
    let mut ke = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            let uc = 0.5 * (f64::from(u[j * (n + 1) + i]) + f64::from(u[j * (n + 1) + i + 1]));
            let vc = 0.5 * (f64::from(v[j * n + i]) + f64::from(v[(j + 1) * n + i]));
            let x = (i as f64 + 0.5) * dx;
            let y = (j as f64 + 0.5) * dx;
            let (ue, ve) = taylor_green_velocity(x, y);
            let du = uc - ue;
            let dv = vc - ve;
            err_sq += du * du + dv * dv;
            ref_sq += ue * ue + ve * ve;
            linf = linf.max(du.abs()).max(dv.abs());
            ke += 0.5 * (uc * uc + vc * vc) * dx * dx;
        }
    }
    ((err_sq / ref_sq).sqrt(), linf, ke)
}

pub fn run_taylor_green(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    n: u32,
    mode: TgDtMode,
) -> TgResult {
    let nu = n as usize;
    let dims = GridDims::new(n, n);
    let mut fluid = GpuFluid::new(device, dims);
    fluid.pressure_solver = PressureSolverKind::Multigrid;
    fluid.boundary = BoundaryConfig::closed();
    reset_fluid(device, queue, &mut fluid);
    fluid.write_boundary_uniform(queue, None, None);
    fluid.write_solid_uniform(queue, FIXED_DT, 0.02, &[], None);

    let (u0, v0) = tg_streamfunction_faces(nu);
    upload(queue, fluid.buffers.u.read(), &u0);
    upload(queue, fluid.buffers.v.read(), &v0);
    let div_init = face_divergence(&u0, &v0, nu);
    let (_, _, ke_init) = tg_cell_error(&u0, &v0, nu);

    let dt = match mode {
        TgDtMode::Fixed => FIXED_DT,
        TgDtMode::CflScaled => 0.5 / n as f32,
    };
    let total_time = 1.0_f64;
    let steps = (total_time / f64::from(dt)).round() as u32;
    fluid.write_step_uniforms(queue, dt, 0.0, 0.0, 0.0, SourceUniform::default());
    run_steps(device, queue, &mut fluid, steps, |fluid, enc| {
        fluid.encode_step_visual(enc, 0.0, 0.0, false, false);
    });

    let u = read_u(device, queue, &fluid);
    let v = read_v(device, queue, &fluid);
    let div = face_divergence(&u, &v, nu);
    let (rel_l2, linf, ke_final) = tg_cell_error(&u, &v, nu);
    TgResult {
        n,
        mode,
        dt,
        steps,
        total_time: f64::from(steps) * f64::from(dt),
        rel_l2,
        linf,
        ke_rel_drift: (ke_final - ke_init) / ke_init,
        div_init_max: div_init.max,
        div_max: div.max,
        div_rms: div.rms,
    }
}

#[derive(Debug, Clone)]
pub struct TracerResult {
    pub vel_n: u32,
    pub tracer_n: u32,
    pub total_time: f64,
    pub mass_initial: f64,
    pub mass_final: f64,
    pub mass_rel_drift: f64,
    pub rel_l2: f64,
    pub linf: f64,
    pub max_velocity_dev: f32,
}

pub const UNIFORM_FLOW_U: f64 = 0.5;
pub const TRACER_BLOB_X: f64 = 0.30;
pub const TRACER_BLOB_Y: f64 = 0.50;
pub const TRACER_BLOB_RADIUS: f64 = 0.12;
pub const TRACER_BLOB_T: f64 = 0.5;

pub fn tracer_bump(x: f64, y: f64, cx: f64, cy: f64, radius: f64) -> f64 {
    let qx = (x - cx) / radius;
    let qy = (y - cy) / radius;
    let q = qx * qx + qy * qy;
    if q < 1.0 { (1.0 - q).powi(2) } else { 0.0 }
}

fn channel_boundary(inflow_speed: f32) -> BoundaryConfig {
    let port = |edge, kind, speed| BoundaryPort {
        edge,
        b0: 0,
        b1: 64,
        kind,
        speed,
        inflow_mode: InflowMode::TotalPressurePlenum,
        mach_saved: false,
    };
    BoundaryConfig {
        ports: vec![
            port(BoundaryEdge::Left, BoundaryKind::Inflow, inflow_speed),
            port(BoundaryEdge::Right, BoundaryKind::Outflow, 0.0),
            port(BoundaryEdge::Top, BoundaryKind::Outflow, 0.0),
            port(BoundaryEdge::Bottom, BoundaryKind::Outflow, 0.0),
        ],
    }
}

pub fn run_uniform_flow_tracer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    vel_n: u32,
    tracer_n: u32,
) -> TracerResult {
    let dims = GridDims::new(vel_n, tracer_n);
    let mut fluid = GpuFluid::new(device, dims);
    fluid.boundary = channel_boundary(UNIFORM_FLOW_U as f32);
    reset_fluid(device, queue, &mut fluid);
    fluid.write_boundary_uniform(queue, None, None);
    fluid.write_solid_uniform(queue, FIXED_DT, 0.02, &[], None);

    let u0 = vec![UNIFORM_FLOW_U as f32; dims.u_faces()];
    let v0 = vec![0.0_f32; dims.v_faces()];
    upload(queue, fluid.buffers.u.read(), &u0);
    upload(queue, fluid.buffers.v.read(), &v0);

    let tn = tracer_n as usize;
    let tdx = 1.0 / tracer_n as f64;
    let mut tracer0 = vec![[0.0_f32; 4]; dims.tracer_cells()];
    let mut mass_initial = 0.0_f64;
    for j in 0..tn {
        for i in 0..tn {
            let x = (i as f64 + 0.5) * tdx;
            let y = (j as f64 + 0.5) * tdx;
            let f = tracer_bump(x, y, TRACER_BLOB_X, TRACER_BLOB_Y, TRACER_BLOB_RADIUS);
            tracer0[j * tn + i] = [f as f32, 0.0, 0.0, f as f32];
            mass_initial += f * tdx * tdx;
        }
    }
    upload(queue, fluid.buffers.tracer.read(), &tracer0);

    let steps = (TRACER_BLOB_T / f64::from(FIXED_DT)).round() as u32;
    let total_time = f64::from(steps) * f64::from(FIXED_DT);
    fluid.write_step_uniforms(queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    run_steps(device, queue, &mut fluid, steps, |fluid, enc| {
        fluid.encode_step_visual(enc, 0.0, 0.0, false, true);
    });

    let tracer = read_tracer(device, queue, &fluid);
    let u = read_u(device, queue, &fluid);
    let v = read_v(device, queue, &fluid);
    let exact_cx = TRACER_BLOB_X + UNIFORM_FLOW_U * total_time;
    let mut err = vec![0.0_f64; tracer.len()];
    let mut reference = vec![0.0_f64; tracer.len()];
    let mut mass_final = 0.0_f64;
    for j in 0..tn {
        for i in 0..tn {
            let idx = j * tn + i;
            let x = (i as f64 + 0.5) * tdx;
            let y = (j as f64 + 0.5) * tdx;
            let smoke = f64::from(tracer[idx][3]);
            let exact = tracer_bump(x, y, exact_cx, TRACER_BLOB_Y, TRACER_BLOB_RADIUS);
            err[idx] = smoke - exact;
            reference[idx] = exact;
            mass_final += smoke * tdx * tdx;
        }
    }
    let n = norms(&err, &reference);
    let max_velocity_dev = u
        .iter()
        .map(|&x| (x - UNIFORM_FLOW_U as f32).abs())
        .chain(v.iter().map(|x| x.abs()))
        .fold(0.0_f32, f32::max);
    TracerResult {
        vel_n,
        tracer_n,
        total_time,
        mass_initial,
        mass_final,
        mass_rel_drift: (mass_final - mass_initial) / mass_initial,
        rel_l2: n.rel_l2,
        linf: n.linf,
        max_velocity_dev,
    }
}

#[derive(Debug, Clone)]
pub struct ThermalResult {
    pub n: u32,
    pub domain_m: f32,
    pub alpha: f32,
    pub diff_substeps: u32,
    pub total_time: f64,
    pub rel_l2: f64,
    pub linf: f64,
    pub mean_final: f64,
}

pub const THERMAL_AMPLITUDE: f64 = 2.0;
pub const THERMAL_TOTAL_TIME: f64 = 5.0;

pub fn run_thermal_mode(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    n: u32,
    domain_m: f32,
) -> ThermalResult {
    let nu = n as usize;
    let dims = GridDims::new(n, n);
    let mut fluid = GpuFluid::new(device, dims);
    fluid.domain_m = domain_m;
    fluid.boundary = BoundaryConfig::closed();
    reset_fluid(device, queue, &mut fluid);
    fluid.write_boundary_uniform(queue, None, None);
    fluid.write_solid_uniform(queue, FIXED_DT, 0.02, &[], None);

    let dx = 1.0 / n as f64;
    let mut temp0 = vec![[0.0_f32; 4]; dims.vel_cells()];
    for j in 0..nu {
        for i in 0..nu {
            let x = (i as f64 + 0.5) * dx;
            let y = (j as f64 + 0.5) * dx;
            let t = THERMAL_AMPLITUDE * (PI * x).cos() * (PI * y).cos();
            temp0[j * nu + i] = [t as f32, 0.0, 0.0, 0.0];
        }
    }
    upload(queue, fluid.buffers.temperature.read(), &temp0);

    let steps = (THERMAL_TOTAL_TIME / f64::from(FIXED_DT)).round() as u32;
    let total_time = f64::from(steps) * f64::from(FIXED_DT);
    fluid.write_step_uniforms(queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let diff_substeps = fluid.diff_substeps;
    run_steps(device, queue, &mut fluid, steps, |fluid, enc| {
        fluid.encode_step_visual(enc, 0.0, 0.0, false, false);
    });

    let temp = read_temperature(device, queue, &fluid);
    let alpha = f64::from(Scales::new(domain_m).thermal_diff_sim());
    let mut err = vec![0.0_f64; temp.len()];
    let mut reference = vec![0.0_f64; temp.len()];
    let mut sum = 0.0_f64;
    for j in 0..nu {
        for i in 0..nu {
            let idx = j * nu + i;
            let x = (i as f64 + 0.5) * dx;
            let y = (j as f64 + 0.5) * dx;
            let exact = thermal_mode(x, y, THERMAL_AMPLITUDE, alpha, total_time);
            let got = f64::from(temp[idx][0]);
            err[idx] = got - exact;
            reference[idx] = exact;
            sum += got;
        }
    }
    let nrm = norms(&err, &reference);
    ThermalResult {
        n,
        domain_m,
        alpha: Scales::new(domain_m).thermal_diff_sim(),
        diff_substeps,
        total_time,
        rel_l2: nrm.rel_l2,
        linf: nrm.linf,
        mean_final: sum / temp.len() as f64,
    }
}

#[derive(Debug, Clone)]
pub struct PlumeResult {
    pub n: u32,
    pub total_time: f64,
    pub arrival_time: f64,
    pub target_y: f64,
    pub initial_centroid_y: f64,
}

pub const PLUME_CENTER_Y: f64 = 0.80;
pub const PLUME_RADIUS: f64 = 0.13;
pub const PLUME_AMPLITUDE: f64 = 4.0;
pub const PLUME_TARGET_Y: f64 = 0.60;

fn temperature_centroid_y(temp: &[[f32; 4]], n: usize) -> f64 {
    let dx = 1.0 / n as f64;
    let mut sum = 0.0_f64;
    let mut weighted = 0.0_f64;
    for j in 0..n {
        let y = (j as f64 + 0.5) * dx;
        for i in 0..n {
            let t = f64::from(temp[j * n + i][0]);
            sum += t;
            weighted += t * y;
        }
    }
    weighted / sum
}

pub fn run_plume_arrival(device: &wgpu::Device, queue: &wgpu::Queue, n: u32) -> PlumeResult {
    let nu = n as usize;
    let dims = GridDims::new(n, n);
    let mut fluid = GpuFluid::new(device, dims);
    fluid.boundary = BoundaryConfig::closed();
    reset_fluid(device, queue, &mut fluid);
    fluid.write_boundary_uniform(queue, None, None);
    fluid.write_solid_uniform(queue, FIXED_DT, 0.02, &[], None);

    let dx = 1.0 / n as f64;
    let mut temp = vec![[0.0_f32; 4]; dims.vel_cells()];
    for j in 0..nu {
        for i in 0..nu {
            let x = (i as f64 + 0.5) * dx;
            let y = (j as f64 + 0.5) * dx;
            let qx = (x - 0.5) / PLUME_RADIUS;
            let qy = (y - PLUME_CENTER_Y) / PLUME_RADIUS;
            let q = qx * qx + qy * qy;
            let t = if q < 1.0 {
                PLUME_AMPLITUDE * (1.0 - q).powi(2)
            } else {
                0.0
            };
            temp[j * nu + i] = [t as f32, 0.0, 0.0, 0.0];
        }
    }
    upload(queue, fluid.buffers.temperature.read(), &temp);
    let initial_centroid = temperature_centroid_y(&temp, nu);

    fluid.write_step_uniforms(queue, FIXED_DT, 0.0, 1.7, 0.15, SourceUniform::default());
    let max_steps = 480u32;
    let check_every = 4u32;
    let mut prev_t = 0.0_f64;
    let mut prev_y = initial_centroid;
    let mut arrival = None;
    let mut done = 0u32;
    while done < max_steps {
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..check_every {
            fluid.encode_step_visual(&mut enc, 0.0, 1.7, false, false);
        }
        queue.submit(std::iter::once(enc.finish()));
        super::fields::wait(device);
        done += check_every;
        let cur_t = f64::from(done) * f64::from(FIXED_DT);
        let cur_temp = read_temperature(device, queue, &fluid);
        let cur_y = temperature_centroid_y(&cur_temp, nu);
        if cur_y <= PLUME_TARGET_Y {
            let frac = (prev_y - PLUME_TARGET_Y) / (prev_y - cur_y);
            arrival = Some(prev_t + frac * (cur_t - prev_t));
            break;
        }
        prev_t = cur_t;
        prev_y = cur_y;
    }
    let arrival_time = arrival.expect("plume did not cross target y within max steps");
    PlumeResult {
        n,
        total_time: prev_t,
        arrival_time,
        target_y: PLUME_TARGET_Y,
        initial_centroid_y: initial_centroid,
    }
}

pub fn order_rows(values: &[(u32, f64)]) -> Vec<f64> {
    values
        .windows(2)
        .map(|w| {
            let ratio = f64::from(w[1].0) / f64::from(w[0].0);
            order(w[0].1, w[1].1, ratio)
        })
        .collect()
}
