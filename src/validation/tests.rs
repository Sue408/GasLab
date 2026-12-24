use super::*;

fn device() -> (wgpu::Device, wgpu::Queue) {
    crate::test_support::create_headless_device()
}

#[test]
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
fn wedge_oblique_shock_angle_matches_theta_beta_mach() {
    let (device, queue) = device();
    let res = run_wedge(&device, &queue, 256);
    assert_eq!(res.saturated_cells, 0);
    assert!(
        res.beta_err_deg.abs() < 3.0,
        "wedge shock angle error too large: num={} exact={}",
        res.beta_num_deg,
        res.beta_exact_deg
    );
    assert!(res.shock_points >= 5);
}
