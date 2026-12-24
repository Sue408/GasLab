//! Aerodynamic drag vs inviscid control-volume momentum-flux balance (Mach 2 wedge).

use crate::config::{FIXED_DT, SimConfig};
use crate::fluid::GpuFluid;
use crate::fluid::bounds::GM1;
use crate::fluid::fields::{GridDims, SourceUniform};
use crate::presets::PresetId;
use crate::scene::SceneObjects;

use super::analytic::{Prim, conserved_to_prim};
use super::cases_compressible::saturation_count;
use super::fields::{read_conserved, run_steps, wait};

pub const AERO_GRID: u32 = 128;
pub const AERO_TOTAL_TIME: f64 = 1.20;
pub const AERO_X_IN: f64 = 0.10;
pub const AERO_X_OUT: f64 = 0.80;

#[derive(Debug, Clone)]
pub struct AeroMomentumResult {
    pub n: u32,
    pub total_time: f64,
    pub raw_fx: f64,
    pub flux_in: f64,
    pub flux_out: f64,
    pub flux_imbalance: f64,
    pub dp_dt: f64,
    pub balance_fx: f64,
    pub rel_err: f64,
    pub raw_fy: f64,
    pub saturated_cells: usize,
}

fn momentum_flux_x(conserved: &[[f32; 4]], n: usize, col: usize) -> f64 {
    let dx = 1.0 / n as f64;
    let gm1 = f64::from(GM1);
    let mut flux = 0.0_f64;
    for j in 0..n {
        let u = conserved[j * n + col];
        let rho = f64::from(u[0]).max(1e-12);
        let mx = f64::from(u[1]);
        let my = f64::from(u[2]);
        let p = gm1 * (f64::from(u[3]) - 0.5 * (mx * mx + my * my) / rho);
        flux += (mx * mx / rho + p) * dx;
    }
    flux
}

fn x_momentum(conserved: &[[f32; 4]], n: usize, i0: usize, i1: usize) -> f64 {
    let dx = 1.0 / n as f64;
    let mut sum = 0.0_f64;
    for j in 0..n {
        for i in i0..=i1 {
            sum += f64::from(conserved[j * n + i][1]) * dx * dx;
        }
    }
    sum
}

pub fn run_aero_momentum(device: &wgpu::Device, queue: &wgpu::Queue, n: u32) -> AeroMomentumResult {
    let dims = GridDims::new(n, n);
    let mut fluid = GpuFluid::new(device, dims);
    let mut sim = SimConfig::default();
    let mut scene = SceneObjects::default();
    let mut enc = device.create_command_encoder(&Default::default());
    PresetId::SupersonicWedge
        .build()
        .apply(&mut sim, &mut fluid, &mut scene, &mut enc);
    queue.submit(std::iter::once(enc.finish()));
    wait(device);
    fluid.write_boundary_uniform(queue, None, None);
    fluid.write_solid_uniform(queue, FIXED_DT, 1e-4, &scene.shapes, None);
    fluid.write_emitter_uniform(queue, FIXED_DT, &scene.emitters);
    fluid.write_step_uniforms(queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());

    let outer_dt = f64::from(fluid.step_dt());
    let steps = (AERO_TOTAL_TIME / outer_dt).round().max(2.0) as u32;
    run_steps(device, queue, &mut fluid, steps - 1, |fluid, enc| {
        fluid.encode_step_visual(enc, 0.0, 0.0, false, false);
    });
    let pre = read_conserved(device, queue, &fluid);
    run_steps(device, queue, &mut fluid, 1, |fluid, enc| {
        fluid.encode_step_visual(enc, 0.0, 0.0, false, false);
    });
    let post = read_conserved(device, queue, &fluid);

    let mut enc = device.create_command_encoder(&Default::default());
    fluid.schedule_stats_copy(&mut enc);
    queue.submit(std::iter::once(enc.finish()));
    fluid.begin_stats_map();
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    fluid.poll_stats(device);
    let raw = fluid
        .cached_solid_force(0)
        .expect("wedge force readback must be available");

    let nu = n as usize;
    let i_in = ((AERO_X_IN * n as f64).round() as usize).clamp(1, nu - 2);
    let i_out = ((AERO_X_OUT * n as f64).round() as usize).clamp(i_in + 1, nu - 1);
    let flux_in = momentum_flux_x(&post, nu, i_in);
    let flux_out = momentum_flux_x(&post, nu, i_out);
    let flux_imbalance = flux_in - flux_out;
    let p_pre = x_momentum(&pre, nu, i_in, i_out);
    let p_post = x_momentum(&post, nu, i_in, i_out);
    let dp_dt = (p_post - p_pre) / outer_dt;
    let balance_fx = flux_imbalance - dp_dt;
    let raw_fx = f64::from(raw.fx);
    let denom = raw_fx.abs().max(balance_fx.abs()).max(1e-4);
    let rel_err = (raw_fx - balance_fx).abs() / denom;

    let prims: Vec<Prim> = post.iter().map(|&u| conserved_to_prim(u)).collect();
    let (saturated_cells, _, _, _, _) = saturation_count(&prims);

    AeroMomentumResult {
        n,
        total_time: f64::from(steps) * outer_dt,
        raw_fx,
        flux_in,
        flux_out,
        flux_imbalance,
        dp_dt,
        balance_fx,
        rel_err,
        raw_fy: f64::from(raw.fy),
        saturated_cells,
    }
}
