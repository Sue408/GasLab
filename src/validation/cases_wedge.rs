//! Supersonic wedge oblique-shock validation case.

use crate::fluid::solid::ShapeGpu;

use super::analytic::{
    GAMMA, P_AMB, Prim, conserved_to_prim, oblique_post_shock_rho, oblique_shock_beta,
};
use super::cases_compressible::{
    run_compressible_steps, saturation_count, setup_compressible, supersonic_channel,
};
use super::fields::read_conserved;

#[derive(Debug, Clone)]
pub struct WedgeWindow {
    pub label: &'static str,
    pub x0: f64,
    pub x1: f64,
    pub probe_x: f64,
    pub beta_num_deg: f64,
    pub beta_err_deg: f64,
    pub shock_y_num: f64,
    pub shock_y_err: f64,
    pub shock_points: usize,
}

#[derive(Debug, Clone)]
pub struct WedgeResult {
    pub n: u32,
    pub total_time: f64,
    pub beta_exact_deg: f64,
    pub beta_num_deg: f64,
    pub beta_err_deg: f64,
    pub probe_x: f64,
    pub shock_y_num: f64,
    pub shock_y_exact: f64,
    pub shock_y_err: f64,
    pub shock_points: usize,
    pub windows: Vec<WedgeWindow>,
    pub saturated_cells: usize,
    pub raw_rho: (f32, f32),
    pub raw_p: (f32, f32),
}

pub const WEDGE_MACH: f64 = 2.0;
pub const WEDGE_THETA_DEG: f64 = 10.0;
pub const WEDGE_APEX_X: f64 = 0.20;
pub const WEDGE_BASE_X: f64 = 0.44;
pub const WEDGE_CENTER_Y: f64 = 0.50;
pub const WEDGE_T: f64 = 0.35;
pub const WEDGE_MEASURE_X0: f64 = 0.30;
pub const WEDGE_MEASURE_X1: f64 = 0.42;
pub const WEDGE_PROBE_X: f64 = 0.36;

/// Multiple fit windows show shock-line sensitivity (near-apex solid staircasing vs downstream
/// expansion/curvature) instead of relying on a single probe.
pub const WEDGE_WINDOWS: [(&str, f64, f64, f64); 3] = [
    ("near-apex", 0.26, 0.36, 0.31),
    ("primary", WEDGE_MEASURE_X0, WEDGE_MEASURE_X1, WEDGE_PROBE_X),
    ("downstream", 0.46, 0.60, 0.55),
];

pub fn run_wedge(device: &wgpu::Device, queue: &wgpu::Queue, n: u32) -> WedgeResult {
    let nu = n as usize;
    let dx = 1.0 / n as f64;
    let half_len = 0.5 * (WEDGE_BASE_X - WEDGE_APEX_X);
    // ShapeGpu::wedge spans lx in [-p0, p0], so the slope is p1 / (2 * p0).
    let half_height = 2.0 * half_len * (WEDGE_THETA_DEG.to_radians()).tan();
    let shape = ShapeGpu::wedge(
        (0.5 * (WEDGE_APEX_X + WEDGE_BASE_X)) as f32,
        WEDGE_CENTER_Y as f32,
        half_len as f32,
        half_height as f32,
        0.0,
    );
    let shapes = [shape];
    let ambient = Prim {
        rho: 1.0,
        u: WEDGE_MACH,
        v: 0.0,
        p: P_AMB,
    };
    let initial = vec![ambient.conserved(); nu * nu];
    let mut fluid = setup_compressible(
        device,
        queue,
        n,
        supersonic_channel(WEDGE_MACH as f32),
        &shapes,
        &initial,
    );
    let outer_dt = fluid.step_dt();
    let steps = (WEDGE_T / f64::from(outer_dt)).round() as u32;
    let total_time = f64::from(steps) * f64::from(outer_dt);
    run_compressible_steps(device, queue, &mut fluid, steps);
    let conserved = read_conserved(device, queue, &fluid);
    let prims: Vec<Prim> = conserved.iter().map(|&u| conserved_to_prim(u)).collect();
    let (saturated_cells, rho_min, rho_max, p_min, p_max) = saturation_count(&prims);

    let beta_exact = oblique_shock_beta(WEDGE_MACH, WEDGE_THETA_DEG.to_radians(), GAMMA);
    let rho2 = oblique_post_shock_rho(WEDGE_MACH, beta_exact, GAMMA);
    let threshold = 0.5 * (1.0 + rho2);
    let min_x = WEDGE_WINDOWS
        .iter()
        .map(|w| w.1)
        .fold(f64::INFINITY, f64::min);
    let max_x = WEDGE_WINDOWS
        .iter()
        .map(|w| w.2)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut points: Vec<(f64, f64)> = Vec::new();
    for i in 0..nu {
        let x = (i as f64 + 0.5) * dx;
        if x < min_x || x > max_x {
            continue;
        }
        let mut crossing = None;
        for j in 1..nu {
            let prev = prims[(j - 1) * nu + i].rho;
            let cur = prims[j * nu + i].rho;
            if prev < threshold && cur >= threshold {
                let y0 = (j as f64 - 1.0 + 0.5) * dx;
                let frac = (threshold - prev) / (cur - prev);
                let y = y0 + frac * dx;
                if y > 0.04 && y < 0.46 {
                    crossing = Some(y);
                }
                break;
            }
        }
        if let Some(y) = crossing {
            points.push((x, y));
        }
    }

    let mut windows = Vec::with_capacity(WEDGE_WINDOWS.len());
    for &(label, x0, x1, probe_x) in &WEDGE_WINDOWS {
        let window_points: Vec<(f64, f64)> = points
            .iter()
            .copied()
            .filter(|p| p.0 >= x0 && p.0 <= x1)
            .collect();
        assert!(
            window_points.len() >= 5,
            "wedge window {label} found only {} columns",
            window_points.len()
        );
        let npts = window_points.len() as f64;
        let mean_x = window_points.iter().map(|p| p.0).sum::<f64>() / npts;
        let mean_y = window_points.iter().map(|p| p.1).sum::<f64>() / npts;
        let cov = window_points
            .iter()
            .map(|p| (p.0 - mean_x) * (p.1 - mean_y))
            .sum::<f64>();
        let var = window_points
            .iter()
            .map(|p| (p.0 - mean_x).powi(2))
            .sum::<f64>();
        let slope = cov / var;
        let intercept = mean_y - slope * mean_x;
        let beta_num = (-slope).atan();
        let shock_y_num = intercept + slope * probe_x;
        let shock_y_exact = WEDGE_CENTER_Y - (probe_x - WEDGE_APEX_X) * beta_exact.tan();
        windows.push(WedgeWindow {
            label,
            x0,
            x1,
            probe_x,
            beta_num_deg: beta_num.to_degrees(),
            beta_err_deg: (beta_num - beta_exact).to_degrees(),
            shock_y_num,
            shock_y_err: shock_y_num - shock_y_exact,
            shock_points: window_points.len(),
        });
    }
    let primary = windows
        .iter()
        .find(|w| w.label == "primary")
        .expect("primary wedge window");
    WedgeResult {
        n,
        total_time,
        beta_exact_deg: beta_exact.to_degrees(),
        beta_num_deg: primary.beta_num_deg,
        beta_err_deg: primary.beta_err_deg,
        probe_x: primary.probe_x,
        shock_y_num: primary.shock_y_num,
        shock_y_exact: WEDGE_CENTER_Y - (primary.probe_x - WEDGE_APEX_X) * beta_exact.tan(),
        shock_y_err: primary.shock_y_err,
        shock_points: primary.shock_points,
        windows,
        saturated_cells,
        raw_rho: (rho_min, rho_max),
        raw_p: (p_min, p_max),
    }
}
