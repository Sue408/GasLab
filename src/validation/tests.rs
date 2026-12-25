use super::*;

fn device() -> (wgpu::Device, wgpu::Queue) {
    crate::test_support::create_headless_device()
}

#[test]
#[ignore = "heavy GPU validation: 64-256 grid runs (run with --ignored --test-threads=1)"]
fn thermal_diffusion_single_mode_matches_analytic_decay() {
    let (device, queue) = device();
    let res = run_thermal_mode(&device, &queue, 128, 0.2);
    assert!(
        res.rel_l2 < 1e-2,
        "single-mode thermal decay error too high: {:.3e}",
        res.rel_l2
    );
    assert!(res.rel_l2 > 0.0);
}

#[test]
#[ignore = "heavy GPU validation: 64-256 grid runs (run with --ignored --test-threads=1)"]
fn wall_potential_projection_recovers_zero_velocity_and_pressure() {
    let (device, queue) = device();
    let res = run_wall_projection(&device, &queue, 64, 12);
    assert!(res.pre_div_max > 1.0, "fixture must start with divergence");
    assert!(
        res.wall_normal_max < 1e-6,
        "wall normal velocity leaked: {}",
        res.wall_normal_max
    );
    assert!(
        res.vel_res_max < 2e-2 && res.post_div_rms < 0.05,
        "projection residual too high: vel={} div={}",
        res.vel_res_max,
        res.post_div_rms
    );
    assert!(
        res.pressure_rel_l2 < 0.05,
        "pressure does not match wall-Neumann potential: {}",
        res.pressure_rel_l2
    );
}

#[test]
#[ignore = "heavy GPU validation: 64-256 grid runs (run with --ignored --test-threads=1)"]
fn uniform_flow_tracer_conserves_mass_and_shape() {
    let (device, queue) = device();
    let res = run_uniform_flow_tracer(&device, &queue, 128, 128);
    assert!(
        res.max_velocity_dev < 1e-5,
        "uniform channel flow drifted: {}",
        res.max_velocity_dev
    );
    assert!(
        res.mass_rel_drift.abs() < 5e-3,
        "tracer mass drift too high: {:.3e} (init={}, final={})",
        res.mass_rel_drift,
        res.mass_initial,
        res.mass_final
    );
    assert!(
        res.rel_l2 < 0.15,
        "tracer advection error too high: {}",
        res.rel_l2
    );
}

#[test]
#[ignore = "heavy GPU validation: 64-256 grid runs (run with --ignored --test-threads=1)"]
fn sod_shock_stays_within_solver_bounds_and_near_exact_position() {
    let (device, queue) = device();
    let res = run_sod(&device, &queue, 128);
    assert_eq!(res.saturated_cells, 0);
    assert!(
        res.shock_pos_err.abs() < 0.03,
        "Sod shock position error too high: num={} exact={}",
        res.shock_x_num,
        res.shock_x_exact
    );
    assert!(
        res.mass_rel_drift.abs() < 1e-4 && res.energy_rel_drift.abs() < 1e-4,
        "Sod conservation drift too high: mass={} energy={}",
        res.mass_rel_drift,
        res.energy_rel_drift
    );
}

#[test]
#[ignore = "heavy GPU validation: 64-256 grid runs (run with --ignored --test-threads=1)"]
fn isentropic_vortex_stays_near_ambient_and_translates() {
    let (device, queue) = device();
    let res = run_isentropic_vortex(&device, &queue, 128);
    assert_eq!(res.saturated_cells, 0);
    assert!(
        (res.center_x_err).abs() < 0.03 && (res.center_y_err).abs() < 0.03,
        "vortex center drifted: dx={} dy={}",
        res.center_x_err,
        res.center_y_err
    );
    assert!(res.rho_rel_l2 < 0.1 && res.vel_rel_l2 < 0.1);
}

#[test]
#[ignore = "heavy GPU validation: 64-256 grid runs (run with --ignored --test-threads=1)"]
fn wedge_oblique_shock_angle_matches_theta_beta_mach() {
    let (device, queue) = device();
    let res = run_wedge(&device, &queue, 256);
    assert_eq!(res.saturated_cells, 0);
    assert!(
        res.beta_err_deg.abs() < 3.0,
        "wedge primary shock-angle error too large: num={} exact={}",
        res.beta_num_deg,
        res.beta_exact_deg
    );
    assert_eq!(res.windows.len(), 3);
    for w in &res.windows {
        assert!(
            w.beta_num_deg.is_finite() && w.beta_err_deg.is_finite(),
            "wedge window {} non-finite",
            w.label
        );
        assert!(
            w.shock_points >= 5,
            "wedge window {} too few points",
            w.label
        );
    }
}

#[test]
#[ignore = "heavy GPU validation: 64-256 grid runs (run with --ignored --test-threads=1)"]
fn reactive_detonation_speed_and_pressure_match_cj_theory() {
    let (device, queue) = device();
    let res = run_detonation(&device, &queue, DETONATION_GRID);
    assert_eq!(res.saturated_cells, 0);
    assert!(
        res.speed_rel_err.abs() < 0.10,
        "CJ detonation speed error too high: measured={} CJ={} err={:.2}%",
        res.measured_speed,
        res.cj_mach,
        res.speed_rel_err * 100.0
    );
    assert!(
        res.peak_pressure_ratio > 0.95 && res.peak_pressure_ratio < 1.65,
        "detonation peak pressure out of CJ/von-Neumann range: peak={} ratio={}",
        res.peak_pressure,
        res.peak_pressure_ratio
    );
    assert!(
        res.fuel_remaining_frac < 0.60,
        "self-sustaining detonation did not consume enough fuel: left={}",
        res.fuel_remaining_frac
    );
}

#[test]
#[ignore = "heavy GPU validation: 64-256 grid runs (run with --ignored --test-threads=1)"]
fn sponge_outflow_has_small_incident_shock_reflection() {
    let (device, queue) = device();
    let res = run_sponge_reflection(&device, &queue, SPONGE_GRID);
    assert!(
        res.wall_peak_abs > 0.10,
        "closed-wall baseline did not reflect incident shock: {}",
        res.wall_peak_abs
    );
    assert!(
        res.relative_reflection < 0.10,
        "sponge reflection ratio too high: sponge={} wall={} ratio={}",
        res.sponge_peak_abs,
        res.wall_peak_abs,
        res.relative_reflection
    );
}

#[test]
#[ignore = "heavy GPU validation: 64-256 grid runs (run with --ignored --test-threads=1)"]
fn pinned_rotor_gpu_torque_and_damping_balance() {
    let (device, queue) = device();
    let res = run_hinge_balance(&device, &queue, FSI_GRID);
    assert!(
        res.mean_omega > 1.0
            && res.omega_max > 3.0
            && res.omega_min > -24.0
            && res.omega_max < 24.0,
        "pinned rotor spin out of range: mean={} range=[{},{}]",
        res.mean_omega,
        res.omega_min,
        res.omega_max
    );
    assert!(
        res.final_torque_gpu.abs() > 1e-3,
        "pinned rotor GPU torque too small: {:+.5e}",
        res.final_torque_gpu
    );
    assert!(
        res.torque_rel_err < 0.005,
        "pinned rotor GPU torque does not match readback pressure integral: rel_err={:.4}% gpu={:+.5e} readback={:+.5e}",
        res.torque_rel_err * 100.0,
        res.final_torque_gpu,
        res.readback_torque
    );
    assert!(
        res.total_angle_deg > 300.0,
        "pinned rotor did not rotate enough: unwrapped angle={} deg",
        res.total_angle_deg
    );
}

#[test]
#[ignore = "heavy GPU validation: 64-256 grid runs (run with --ignored --test-threads=1)"]
fn wedge_aerodynamic_drag_matches_control_volume_momentum_flux() {
    let (device, queue) = device();
    let res = run_aero_momentum(&device, &queue, AERO_GRID);
    assert_eq!(res.saturated_cells, 0);
    assert!(
        res.raw_fx > 0.02 && res.raw_fy.abs() < res.raw_fx * 0.05,
        "symmetric wedge force invalid: fx={} fy={}",
        res.raw_fx,
        res.raw_fy
    );
    assert!(
        res.rel_err < 0.10,
        "wedge drag does not match momentum flux balance: raw={} balance={} rel_err={:.2}%",
        res.raw_fx,
        res.balance_fx,
        res.rel_err * 100.0
    );
}
