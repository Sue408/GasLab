//! Compressible Euler analytical/standard validation cases.

use crate::config::{FIXED_DT, SolverMode};
use crate::fluid::GpuFluid;
use crate::fluid::boundary::{
    BoundaryConfig, BoundaryEdge, BoundaryKind, BoundaryPort, InflowMode,
};
use crate::fluid::bounds;
use crate::fluid::fields::{GridDims, SourceUniform};
use crate::fluid::solid::ShapeGpu;

use super::analytic::{
    P_AMB, Prim, SodExact, VORTEX_MACH, VORTEX_T, VORTEX_X0, VORTEX_Y0, conserved_to_prim,
    vortex_prim,
};
use super::fields::{read_conserved, reset_fluid, run_steps, solid_fraction_cpu, upload};
use super::metrics::{norms, order};

const RHO_MIN: f64 = bounds::RHO_MIN as f64;
const RHO_MAX: f64 = bounds::RHO_MAX as f64;
const P_MIN: f64 = bounds::P_MIN as f64;
const P_MAX: f64 = bounds::P_MAX as f64;
const THETA_MAX: f64 = bounds::THETA_MAX as f64;
const VEL_MAX: f64 = bounds::VEL_MAX as f64;

pub(super) fn supersonic_channel(mach: f32) -> BoundaryConfig {
    let port = |edge, kind, speed, inflow_mode| BoundaryPort {
        edge,
        b0: 0,
        b1: 64,
        kind,
        speed,
        inflow_mode,
        mach_saved: inflow_mode == InflowMode::MachFreestream,
    };
    BoundaryConfig {
        ports: vec![
            port(
                BoundaryEdge::Left,
                BoundaryKind::Inflow,
                mach,
                InflowMode::MachFreestream,
            ),
            port(
                BoundaryEdge::Right,
                BoundaryKind::Outflow,
                0.0,
                InflowMode::TotalPressurePlenum,
            ),
            port(
                BoundaryEdge::Top,
                BoundaryKind::Outflow,
                0.0,
                InflowMode::TotalPressurePlenum,
            ),
            port(
                BoundaryEdge::Bottom,
                BoundaryKind::Outflow,
                0.0,
                InflowMode::TotalPressurePlenum,
            ),
        ],
    }
}

pub(super) fn setup_compressible(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    n: u32,
    boundary: BoundaryConfig,
    shapes: &[ShapeGpu],
    initial: &[[f32; 4]],
) -> GpuFluid {
    let dims = GridDims::new(n, n);
    let mut fluid = GpuFluid::new(device, dims);
    fluid.solver_mode = SolverMode::Compressible;
    fluid.boundary = boundary;
    fluid.domain_m = 1.0;
    reset_fluid(device, queue, &mut fluid);
    fluid.write_boundary_uniform(queue, None, None);
    let outer_dt = fluid.step_dt();
    fluid.write_solid_uniform(queue, outer_dt, 0.02, shapes, None);
    if !shapes.is_empty() {
        let frac = solid_fraction_cpu(shapes, dims);
        upload(queue, &fluid.buffers.solid_fraction, &frac);
    }
    let (substeps, _) = fluid
        .compressible_schedule()
        .expect("compressible schedule");
    assert_eq!(
        substeps % 2,
        0,
        "validation aborts on odd substep schedules: initial conserved buffer parity would change"
    );
    assert_eq!(initial.len(), dims.vel_cells());
    let packed = fluid.pack_compressible_conserved(initial);
    upload(
        queue,
        fluid.compressible_conserved().expect("conserved buffer"),
        &packed,
    );
    fluid.write_step_uniforms(queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    fluid
}

pub(super) fn run_compressible_steps(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    fluid: &mut GpuFluid,
    steps: u32,
) {
    run_steps(device, queue, fluid, steps, |fluid, enc| {
        fluid.encode_step_visual(enc, 0.0, 0.0, false, false);
    });
}

pub(super) fn saturation_count(prims: &[Prim]) -> (usize, f32, f32, f32, f32) {
    let mut saturated = 0usize;
    let mut rho_min = f32::INFINITY;
    let mut rho_max = f32::NEG_INFINITY;
    let mut p_min = f32::INFINITY;
    let mut p_max = f32::NEG_INFINITY;
    for &w in prims {
        rho_min = rho_min.min(w.rho as f32);
        rho_max = rho_max.max(w.rho as f32);
        p_min = p_min.min(w.p as f32);
        p_max = p_max.max(w.p as f32);
        let p_max = P_MAX.min(w.rho * P_AMB * THETA_MAX);
        if !w.rho.is_finite()
            || !w.u.is_finite()
            || !w.v.is_finite()
            || !w.p.is_finite()
            || w.rho <= RHO_MIN + 1e-4
            || w.rho >= RHO_MAX - 1e-4
            || w.p <= P_MIN + 1e-4
            || w.p >= p_max - 1e-4
            || w.u.abs() >= VEL_MAX - 1e-3
            || w.v.abs() >= VEL_MAX - 1e-3
        {
            saturated += 1;
        }
    }
    (saturated, rho_min, rho_max, p_min, p_max)
}

fn total_mass_energy(conserved: &[[f32; 4]], n: usize) -> (f64, f64) {
    let cell_area = (1.0 / n as f64) * (1.0 / n as f64);
    let mut mass = 0.0_f64;
    let mut energy = 0.0_f64;
    for u in conserved {
        mass += f64::from(u[0]) * cell_area;
        energy += f64::from(u[3]) * cell_area;
    }
    (mass, energy)
}

#[derive(Debug, Clone)]
pub struct SodResult {
    pub n: u32,
    pub total_time: f64,
    pub p_star: f64,
    pub shock_x_exact: f64,
    pub shock_x_num: f64,
    pub shock_pos_err: f64,
    pub arrival_time_err: f64,
    pub rho_rel_l2: f64,
    pub rho_linf: f64,
    pub p_rel_l2: f64,
    pub u_rel_l2: f64,
    pub mass_rel_drift: f64,
    pub energy_rel_drift: f64,
    pub saturated_cells: usize,
    pub raw_rho: (f32, f32),
    pub raw_p: (f32, f32),
}

pub fn run_sod(device: &wgpu::Device, queue: &wgpu::Queue, n: u32) -> SodResult {
    let nu = n as usize;
    let exact = SodExact::new();
    let dx = 1.0 / n as f64;
    let mut initial = Vec::with_capacity(nu * nu);
    for _j in 0..nu {
        for i in 0..nu {
            let x = (i as f64 + 0.5) * dx;
            let w = if x < 0.5 { exact.left } else { exact.right };
            initial.push(w.conserved());
        }
    }
    let (mass0, energy0) = total_mass_energy(&initial, nu);
    let mut fluid = setup_compressible(device, queue, n, BoundaryConfig::closed(), &[], &initial);
    let outer_dt = fluid.step_dt();
    let target_t = 0.2_f64;
    let steps = (target_t / f64::from(outer_dt)).round() as u32;
    let total_time = f64::from(steps) * f64::from(outer_dt);
    run_compressible_steps(device, queue, &mut fluid, steps);
    let conserved = read_conserved(device, queue, &fluid);
    let prims: Vec<Prim> = conserved.iter().map(|&u| conserved_to_prim(u)).collect();
    let (mass1, energy1) = total_mass_energy(&conserved, nu);
    let (saturated_cells, rho_min, rho_max, p_min, p_max) = saturation_count(&prims);

    let mut rho_exact = vec![0.0_f64; nu * nu];
    let mut rho_err = vec![0.0_f64; nu * nu];
    let mut p_exact = vec![0.0_f64; nu * nu];
    let mut p_err = vec![0.0_f64; nu * nu];
    let mut u_exact = vec![0.0_f64; nu * nu];
    let mut u_err = vec![0.0_f64; nu * nu];
    for j in 0..nu {
        for i in 0..nu {
            let idx = j * nu + i;
            let x = (i as f64 + 0.5) * dx;
            let w = exact.sample(x, total_time);
            let got = prims[idx];
            rho_exact[idx] = w.rho;
            rho_err[idx] = got.rho - w.rho;
            p_exact[idx] = w.p;
            p_err[idx] = got.p - w.p;
            u_exact[idx] = w.u;
            u_err[idx] = got.u - w.u;
        }
    }
    let rho_norm = norms(&rho_err, &rho_exact);
    let p_norm = norms(&p_err, &p_exact);
    let u_norm = norms(&u_err, &u_exact);

    let threshold = 0.5 * (exact.rho_star_r + exact.right.rho);
    let mut shock_x = f64::NAN;
    for i in (1..nu).rev() {
        let rho_r = prims[i].rho;
        let rho_l = prims[i - 1].rho;
        if rho_r < threshold && rho_l >= threshold {
            let x_l = (i as f64 - 1.0 + 0.5) * dx;
            let frac = (rho_l - threshold) / (rho_l - rho_r);
            shock_x = x_l + frac * dx;
            break;
        }
    }
    assert!(shock_x.is_finite(), "Sod shock crossing not found");
    let shock_exact = exact.shock_position(total_time);
    let shock_pos_err = shock_x - shock_exact;
    let arrival_time_err = -shock_pos_err / exact.shock_speed;

    SodResult {
        n,
        total_time,
        p_star: exact.p_star,
        shock_x_exact: shock_exact,
        shock_x_num: shock_x,
        shock_pos_err,
        arrival_time_err,
        rho_rel_l2: rho_norm.rel_l2,
        rho_linf: rho_norm.linf,
        p_rel_l2: p_norm.rel_l2,
        u_rel_l2: u_norm.rel_l2,
        mass_rel_drift: (mass1 - mass0) / mass0,
        energy_rel_drift: (energy1 - energy0) / energy0,
        saturated_cells,
        raw_rho: (rho_min, rho_max),
        raw_p: (p_min, p_max),
    }
}

#[derive(Debug, Clone)]
pub struct VortexResult {
    pub n: u32,
    pub total_time: f64,
    pub rho_rel_l2: f64,
    pub rho_linf: f64,
    pub vel_rel_l2: f64,
    pub p_rel_l2: f64,
    pub center_x_err: f64,
    pub center_y_err: f64,
    pub arrival_time: f64,
    pub arrival_time_err: f64,
    pub saturated_cells: usize,
}

pub fn run_isentropic_vortex(device: &wgpu::Device, queue: &wgpu::Queue, n: u32) -> VortexResult {
    let nu = n as usize;
    let dx = 1.0 / n as f64;
    let mut initial = Vec::with_capacity(nu * nu);
    for j in 0..nu {
        for i in 0..nu {
            let x = (i as f64 + 0.5) * dx;
            let y = (j as f64 + 0.5) * dx;
            initial.push(vortex_prim(x, y, 0.0).conserved());
        }
    }
    let mut fluid = setup_compressible(
        device,
        queue,
        n,
        supersonic_channel(VORTEX_MACH as f32),
        &[],
        &initial,
    );
    let outer_dt = fluid.step_dt();
    let steps = (VORTEX_T / f64::from(outer_dt)).round() as u32;
    let total_time = f64::from(steps) * f64::from(outer_dt);
    run_compressible_steps(device, queue, &mut fluid, steps);
    let conserved = read_conserved(device, queue, &fluid);
    let prims: Vec<Prim> = conserved.iter().map(|&u| conserved_to_prim(u)).collect();
    let (saturated_cells, _, _, _, _) = saturation_count(&prims);

    let mut rho_ref = vec![0.0_f64; nu * nu];
    let mut rho_err = vec![0.0_f64; nu * nu];
    let mut p_ref = vec![0.0_f64; nu * nu];
    let mut p_err = vec![0.0_f64; nu * nu];
    let mut vel_ref = vec![0.0_f64; 2 * nu * nu];
    let mut vel_err = vec![0.0_f64; 2 * nu * nu];
    for j in 0..nu {
        for i in 0..nu {
            let idx = j * nu + i;
            let x = (i as f64 + 0.5) * dx;
            let y = (j as f64 + 0.5) * dx;
            let w = vortex_prim(x, y, total_time);
            let got = prims[idx];
            rho_ref[idx] = w.rho;
            rho_err[idx] = got.rho - w.rho;
            p_ref[idx] = w.p;
            p_err[idx] = got.p - w.p;
            vel_ref[2 * idx] = w.u;
            vel_ref[2 * idx + 1] = w.v;
            vel_err[2 * idx] = got.u - w.u;
            vel_err[2 * idx + 1] = got.v - w.v;
        }
    }
    let rho_norm = norms(&rho_err, &rho_ref);
    let p_norm = norms(&p_err, &p_ref);
    let vel_norm = norms(&vel_err, &vel_ref);

    let mut best = (0usize, 0usize);
    let mut best_deficit = f64::NEG_INFINITY;
    for j in 1..nu - 1 {
        for i in 1..nu - 1 {
            let d = P_AMB - prims[j * nu + i].p;
            if d > best_deficit {
                best_deficit = d;
                best = (i, j);
            }
        }
    }
    let (bi, bj) = best;
    let def = |i: usize, j: usize| P_AMB - prims[j * nu + i].p;
    let quad_offset = |left: f64, mid: f64, right: f64| {
        let denom = left - 2.0 * mid + right;
        if denom.abs() > 1e-30 {
            0.5 * dx * (left - right) / denom
        } else {
            0.0
        }
    };
    let cx = (bi as f64 + 0.5) * dx + quad_offset(def(bi - 1, bj), def(bi, bj), def(bi + 1, bj));
    let cy = (bj as f64 + 0.5) * dx + quad_offset(def(bi, bj - 1), def(bi, bj), def(bi, bj + 1));
    let exact_cx = VORTEX_X0 + VORTEX_MACH * total_time;
    let center_x_err = cx - exact_cx;
    let center_y_err = cy - VORTEX_Y0;
    let arrival_time = total_time - center_x_err / VORTEX_MACH;

    VortexResult {
        n,
        total_time,
        rho_rel_l2: rho_norm.rel_l2,
        rho_linf: rho_norm.linf,
        vel_rel_l2: vel_norm.rel_l2,
        p_rel_l2: p_norm.rel_l2,
        center_x_err,
        center_y_err,
        arrival_time,
        arrival_time_err: arrival_time - total_time,
        saturated_cells,
    }
}

pub fn order_pairs(values: &[(u32, f64)]) -> Vec<f64> {
    values
        .windows(2)
        .map(|w| {
            let ratio = f64::from(w[1].0) / f64::from(w[0].0);
            order(w[0].1, w[1].1, ratio)
        })
        .collect()
}
