//! Reactive Euler Chapman-Jouguet detonation validation case (1D y-uniform slab).

use crate::fluid::boundary::BoundaryConfig;
use crate::fluid::bounds::Q_CHEM;

use super::analytic::{GAMMA, P_AMB, Prim, cj_detonation, conserved_to_prim};
use super::cases_compressible::{run_compressible_steps, saturation_count, setup_compressible};
use super::fields::{read_compressible_species, read_conserved, read_pressure, upload};

pub const DETONATION_GRID: u32 = 128;
pub const DETONATION_IGNITE_X0: f64 = 0.10;
pub const DETONATION_IGNITE_X1: f64 = 0.16;
pub const DETONATION_IGNITE_THETA: f64 = 8.0;
pub const DETONATION_SAMPLE_T1: f64 = 0.07;
pub const DETONATION_SAMPLE_T2: f64 = 0.14;

#[derive(Debug, Clone)]
pub struct DetonationResult {
    pub n: u32,
    pub cj_mach: f64,
    pub cj_pressure: f64,
    pub cj_theta: f64,
    pub measured_speed: f64,
    pub speed_rel_err: f64,
    pub peak_pressure: f64,
    pub peak_pressure_ratio: f64,
    pub front_t1: f64,
    pub front_t2: f64,
    pub t1: f64,
    pub t2: f64,
    pub fuel_remaining_frac: f64,
    pub saturated_cells: usize,
    pub raw_rho: (f32, f32),
    pub raw_p: (f32, f32),
}

fn front_x(pressure_gauge: &[f32], n: usize, threshold: f32) -> Option<f64> {
    let dx = 1.0 / n as f64;
    let row = n / 2;
    let base = row * n;
    let mut i = n - 2;
    while i >= 1 {
        let pi = pressure_gauge[base + i];
        let pr = pressure_gauge[base + i + 1];
        if pi > threshold && pr <= threshold {
            let frac = ((pi - threshold) / (pi - pr).max(1e-9)).clamp(0.0, 1.0) as f64;
            return Some((i as f64 + 0.5 + frac) * dx);
        }
        i -= 1;
    }
    if pressure_gauge[base] > threshold {
        return Some(0.5 * dx);
    }
    None
}

pub fn run_detonation(device: &wgpu::Device, queue: &wgpu::Queue, n: u32) -> DetonationResult {
    let nu = n as usize;
    let dx = 1.0 / n as f64;
    let cj = cj_detonation(GAMMA, f64::from(Q_CHEM));
    let mut initial = Vec::with_capacity(nu * nu);
    let mut species = Vec::with_capacity(nu * nu);
    for _j in 0..nu {
        for i in 0..nu {
            let x = (i as f64 + 0.5) * dx;
            let theta = if (DETONATION_IGNITE_X0..=DETONATION_IGNITE_X1).contains(&x) {
                DETONATION_IGNITE_THETA
            } else {
                1.0
            };
            let p = theta * P_AMB;
            let prim = if theta > 1.0 {
                Prim {
                    rho: 1.0,
                    u: 0.0,
                    v: 0.0,
                    p,
                }
            } else {
                Prim {
                    rho: 1.0,
                    u: 0.0,
                    v: 0.0,
                    p: P_AMB,
                }
            };
            initial.push(prim.conserved());
            species.push([1.0_f32, 0.0_f32]);
        }
    }

    let mut fluid = setup_compressible(device, queue, n, BoundaryConfig::closed(), &[], &initial);
    let species_packed = fluid.pack_compressible_species(&species);
    upload(
        queue,
        fluid
            .compressible_species()
            .expect("compressible species buffer"),
        &species_packed,
    );

    let outer_dt = fluid.step_dt();
    let s1 = ((DETONATION_SAMPLE_T1 / f64::from(outer_dt)).round() as u32).max(1);
    let s2 = ((DETONATION_SAMPLE_T2 / f64::from(outer_dt)).round() as u32).max(s1 + 1);
    let threshold = (0.5 * (cj.pressure - P_AMB)) as f32;

    run_compressible_steps(device, queue, &mut fluid, s1);
    let p1 = read_pressure(device, queue, &fluid);
    let front_t1 = front_x(&p1, nu, threshold).expect("first detonation front not found");
    let t1 = f64::from(s1) * f64::from(outer_dt);

    run_compressible_steps(device, queue, &mut fluid, s2 - s1);
    let p2 = read_pressure(device, queue, &fluid);
    let front_t2 = front_x(&p2, nu, threshold).expect("second detonation front not found");
    let t2 = f64::from(s2) * f64::from(outer_dt);
    let measured_speed = (front_t2 - front_t1) / (t2 - t1);

    let conserved = read_conserved(device, queue, &fluid);
    let prims: Vec<Prim> = conserved.iter().map(|&u| conserved_to_prim(u)).collect();
    let (saturated_cells, rho_min, rho_max, p_min, p_max) = saturation_count(&prims);
    let peak_pressure = prims.iter().fold(0.0_f64, |m, w| m.max(w.p));
    let sp = read_compressible_species(device, queue, &fluid);
    let fuel_init: f64 = species.iter().map(|s| f64::from(s[0])).sum();
    let fuel_final: f64 = sp.iter().map(|s| f64::from(s[0])).sum();

    DetonationResult {
        n,
        cj_mach: cj.mach,
        cj_pressure: cj.pressure,
        cj_theta: cj.theta,
        measured_speed,
        speed_rel_err: (measured_speed - cj.mach) / cj.mach,
        peak_pressure,
        peak_pressure_ratio: peak_pressure / cj.pressure,
        front_t1,
        front_t2,
        t1,
        t2,
        fuel_remaining_frac: fuel_final / fuel_init.max(1e-9),
        saturated_cells,
        raw_rho: (rho_min, rho_max),
        raw_p: (p_min, p_max),
    }
}
