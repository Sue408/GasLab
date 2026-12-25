//! Headless M4-1 analytical / convergence validation harness.

use std::time::Instant;

use gaslab::fluid::bounds::P_MAX;
use gaslab::validation::{
    AERO_GRID, DETONATION_GRID, FSI_GRID, GAMMA, P_AMB, PLUME_TARGET_Y, SPONGE_GRID, TgDtMode,
    oblique_post_shock_pressure_ratio, oblique_post_shock_rho, order_pairs, order_rows,
    run_aero_momentum, run_detonation, run_hinge_balance, run_isentropic_vortex, run_plume_arrival,
    run_sod, run_sponge_reflection, run_taylor_green, run_thermal_mode, run_uniform_flow_tracer,
    run_wall_projection, run_wedge,
};

const ALL_CASES: [&str; 13] = [
    "tg",
    "tracer",
    "thermal",
    "wall",
    "plume",
    "sod",
    "vortex",
    "wedge",
    "dmr",
    "detonation",
    "sponge",
    "fsi",
    "aero",
];

fn create_device() -> (wgpu::Device, wgpu::Queue, wgpu::AdapterInfo) {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .expect("headless GPU adapter required for validation");
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gaslab-validation-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .expect("validation device creation failed");
    (device, queue, info)
}

struct Options {
    grids: Vec<u32>,
    cases: Vec<String>,
}

fn parse_args() -> Options {
    let mut opts = Options {
        grids: vec![256, 512, 1024],
        cases: ALL_CASES.iter().map(|s| s.to_string()).collect(),
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--help" | "-h" => {
                println!(
                    "Usage: validate [--grids 256,512,1024] [--cases {}]\nConvergence cases use --grids; new-physics cases detonation/sponge/fsi/aero run at fixed grids {}/{}/{}/{}.\nNote: dmr is a blocked feasibility report only (not run).",
                    ALL_CASES.join(","),
                    DETONATION_GRID,
                    SPONGE_GRID,
                    FSI_GRID,
                    AERO_GRID,
                );
                std::process::exit(0);
            }
            "--grids" => {
                idx += 1;
                opts.grids = args
                    .get(idx)
                    .expect("--grids requires a comma-separated list")
                    .split(',')
                    .map(|v| v.trim().parse::<u32>().expect("invalid grid size"))
                    .collect();
            }
            "--cases" => {
                idx += 1;
                opts.cases = args
                    .get(idx)
                    .expect("--cases requires a comma-separated list")
                    .split(',')
                    .map(|v| v.trim().to_string())
                    .collect();
                for c in &opts.cases {
                    assert!(ALL_CASES.contains(&c.as_str()), "unknown case: {c}");
                }
            }
            other => panic!("unknown argument: {other}"),
        }
        idx += 1;
    }
    opts
}

fn section(title: &str, started: &mut Instant) {
    let elapsed = started.elapsed().as_secs_f64();
    println!("\n=== {title} (elapsed {elapsed:.2}s) ===");
    *started = Instant::now();
}

fn main() {
    let opts = parse_args();
    let (device, queue, info) = create_device();
    println!("[GasLab M4-1 validation]");
    println!(
        "Adapter: {} ({:?}, {:?}) | backend={:?} | driver={} {}",
        info.name, info.backend, info.device_type, info.backend, info.driver, info.driver_info
    );
    println!(
        "Grids: {:?} | cases: {:?} | headless compute only, production solver defaults (MG 4 V-cycles unless noted)",
        opts.grids, opts.cases
    );
    let mut timer = Instant::now();

    if opts.cases.iter().any(|c| c == "tg") {
        section(
            "Incompressible inviscid Taylor-Green (closed free-slip box, T=1.0)",
            &mut timer,
        );
        println!(
            "N | mode | dt | steps | rel_L2 | order | Linf | KE drift | div_init_max | div_max | div_rms"
        );
        for mode in [TgDtMode::CflScaled, TgDtMode::Fixed] {
            let mut rows = Vec::new();
            for &n in &opts.grids {
                let res = run_taylor_green(&device, &queue, n, mode);
                rows.push((n, res.rel_l2));
                let ord = rows
                    .len()
                    .checked_sub(2)
                    .map(|_| order_rows(&rows).last().copied().unwrap_or(f64::NAN))
                    .unwrap_or(f64::NAN);
                println!(
                    "{} | {} | {:.6} | {} | {:.6e} | {:.2} | {:.6e} | {:+.3e} | {:.2e} | {:.2e} | {:.2e}",
                    res.n,
                    res.mode.label(),
                    res.dt,
                    res.steps,
                    res.rel_l2,
                    ord,
                    res.linf,
                    res.ke_rel_drift,
                    res.div_init_max,
                    res.div_max,
                    res.div_rms
                );
            }
        }
    }

    if opts.cases.iter().any(|c| c == "tracer") {
        section(
            "Incompressible uniform channel flow (U=0.5) tracer blob advection, T=0.5",
            &mut timer,
        );
        println!("N(vel/tracer) | rel_L2 | order | Linf | mass_drift | max_vel_dev");
        let mut rows = Vec::new();
        for &n in &opts.grids {
            let res = run_uniform_flow_tracer(&device, &queue, n, n);
            rows.push((n, res.rel_l2));
            let ord = rows
                .len()
                .checked_sub(2)
                .map(|_| order_rows(&rows).last().copied().unwrap_or(f64::NAN))
                .unwrap_or(f64::NAN);
            println!(
                "{}/{} | {:.6e} | {:.2} | {:.6e} | {:+.3e} ({:.6} -> {:.6}) | {:.2e}",
                res.vel_n,
                res.tracer_n,
                res.rel_l2,
                ord,
                res.linf,
                res.mass_rel_drift,
                res.mass_initial,
                res.mass_final,
                res.max_velocity_dev
            );
        }
        let dual = run_uniform_flow_tracer(&device, &queue, 512, 1024);
        println!(
            "{}/{} (production dual-res) | {:.6e} | - | {:.6e} | {:+.3e} ({:.6} -> {:.6}) | {:.2e}",
            dual.vel_n,
            dual.tracer_n,
            dual.rel_l2,
            dual.linf,
            dual.mass_rel_drift,
            dual.mass_initial,
            dual.mass_final,
            dual.max_velocity_dev
        );
    }

    if opts.cases.iter().any(|c| c == "thermal") {
        section(
            "Single-mode thermal diffusion (domain L=0.2 m, cosine Neumann mode, T=5s)",
            &mut timer,
        );
        println!("N | alpha | diff_substeps | rel_L2 | order | Linf | mean_final");
        let mut rows = Vec::new();
        for &n in &opts.grids {
            let res = run_thermal_mode(&device, &queue, n, 0.2);
            rows.push((n, res.rel_l2));
            let ord = rows
                .len()
                .checked_sub(2)
                .map(|_| order_rows(&rows).last().copied().unwrap_or(f64::NAN))
                .unwrap_or(f64::NAN);
            println!(
                "{} | {:.6e} | {} | {:.6e} | {:.2} | {:.6e} | {:+.2e}",
                res.n, res.alpha, res.diff_substeps, res.rel_l2, ord, res.linf, res.mean_final
            );
        }
    }

    if opts.cases.iter().any(|c| c == "wall") {
        section(
            "Wall-Neumann pressure projection of exact discrete gradient (closed box)",
            &mut timer,
        );
        println!(
            "N | V-cycles | pre_div_max | pre_div_rms | post_div_max | post_div_rms | vel_res_max | pressure_rel_L2 | wall_normal_max | grad_gap"
        );
        for &n in &opts.grids {
            for vcycles in [4u32, 12u32] {
                let res = run_wall_projection(&device, &queue, n, vcycles);
                println!(
                    "{} | {} | {:.4e} | {:.4e} | {:.3e} | {:.3e} | {:.3e} | {:.3e} | {:.1e} | {:.2e}",
                    res.n,
                    res.vcycles,
                    res.pre_div_max,
                    res.pre_div_rms,
                    res.post_div_max,
                    res.post_div_rms,
                    res.vel_res_max,
                    res.pressure_rel_l2,
                    res.wall_normal_max,
                    res.shader_grad_gap
                );
            }
        }
    }

    if opts.cases.iter().any(|c| c == "plume") {
        section(
            "Buoyant thermal plume centroid arrival at y=0.60 (closed box, fixed dt=1/120)",
            &mut timer,
        );
        println!("N | initial_y | target_y | arrival_time_s | diff_vs_prev");
        let mut prev: Option<f64> = None;
        for &n in &opts.grids {
            let res = run_plume_arrival(&device, &queue, n);
            let diff = prev.map(|p| res.arrival_time - p);
            println!(
                "{} | {:.5} | {:.2} | {:.6} | {}",
                res.n,
                res.initial_centroid_y,
                PLUME_TARGET_Y,
                res.arrival_time,
                diff.map(|d| format!("{:+.3e}", d))
                    .unwrap_or_else(|| "-".to_owned())
            );
            prev = Some(res.arrival_time);
        }
    }

    if opts.cases.iter().any(|c| c == "sod") {
        section(
            "Compressible Sod shock tube (2D y-uniform, T=0.2)",
            &mut timer,
        );
        println!(
            "N | p_star | shock_num | shock_exact | pos_err | arrival_time_err@0.75 | rho_L2 | order | rho_Linf | p_L2 | u_L2 | mass_drift | energy_drift | sat"
        );
        let mut rows = Vec::new();
        for &n in &opts.grids {
            let res = run_sod(&device, &queue, n);
            rows.push((n, res.rho_rel_l2));
            let ord = rows
                .len()
                .checked_sub(2)
                .map(|_| order_pairs(&rows).last().copied().unwrap_or(f64::NAN))
                .unwrap_or(f64::NAN);
            println!(
                "{} | {:.5} | {:.6} | {:.6} | {:+.3e} | {:+.3e} | {:.6e} | {:.2} | {:.4e} | {:.6e} | {:.6e} | {:+.2e} | {:+.2e} | {} | raw rho=[{:.3},{:.3}] p=[{:.3},{:.3}]",
                res.n,
                res.p_star,
                res.shock_x_num,
                res.shock_x_exact,
                res.shock_pos_err,
                res.arrival_time_err,
                res.rho_rel_l2,
                ord,
                res.rho_linf,
                res.p_rel_l2,
                res.u_rel_l2,
                res.mass_rel_drift,
                res.energy_rel_drift,
                res.saturated_cells,
                res.raw_rho.0,
                res.raw_rho.1,
                res.raw_p.0,
                res.raw_p.1
            );
        }
    }

    if opts.cases.iter().any(|c| c == "vortex") {
        section(
            "Compressible isentropic vortex advection (Mach 0.5, T=0.5, open tunnel)",
            &mut timer,
        );
        println!(
            "N | rho_L2 | order | rho_Linf | vel_L2 | order | p_L2 | center_dx | center_dy | arrival_time | arrival_time_err | sat"
        );
        let mut rho_rows = Vec::new();
        let mut vel_rows = Vec::new();
        for &n in &opts.grids {
            let res = run_isentropic_vortex(&device, &queue, n);
            rho_rows.push((n, res.rho_rel_l2));
            vel_rows.push((n, res.vel_rel_l2));
            let rho_ord = rho_rows
                .len()
                .checked_sub(2)
                .map(|_| order_pairs(&rho_rows).last().copied().unwrap_or(f64::NAN))
                .unwrap_or(f64::NAN);
            let vel_ord = vel_rows
                .len()
                .checked_sub(2)
                .map(|_| order_pairs(&vel_rows).last().copied().unwrap_or(f64::NAN))
                .unwrap_or(f64::NAN);
            println!(
                "{} | {:.6e} | {:.2} | {:.4e} | {:.6e} | {:.2} | {:.6e} | {:+.3e} | {:+.3e} | {:.6} | {:+.3e} | {}",
                res.n,
                res.rho_rel_l2,
                rho_ord,
                res.rho_linf,
                res.vel_rel_l2,
                vel_ord,
                res.p_rel_l2,
                res.center_x_err,
                res.center_y_err,
                res.arrival_time,
                res.arrival_time_err,
                res.saturated_cells
            );
        }
    }

    if opts.cases.iter().any(|c| c == "wedge") {
        section(
            "Compressible Mach 2 wedge shock (half-angle 10 deg, T=0.35, open tunnel)",
            &mut timer,
        );
        println!(
            "N | window | x_range | probe_x | beta_num_deg | beta_exact_deg | beta_err_deg | shock_y_err | points | sat | raw rho | raw p"
        );
        for &n in &opts.grids {
            let res = run_wedge(&device, &queue, n);
            for w in &res.windows {
                println!(
                    "{} | {} | [{:.2},{:.2}] | {:.2} | {:.4} | {:.4} | {:+.4} | {:+.4e} | {} | {} | [{:.3},{:.3}] | [{:.3},{:.3}]",
                    res.n,
                    w.label,
                    w.x0,
                    w.x1,
                    w.probe_x,
                    w.beta_num_deg,
                    res.beta_exact_deg,
                    w.beta_err_deg,
                    w.shock_y_err,
                    w.shock_points,
                    res.saturated_cells,
                    res.raw_rho.0,
                    res.raw_rho.1,
                    res.raw_p.0,
                    res.raw_p.1
                );
            }
        }
    }

    if opts.cases.iter().any(|c| c == "detonation") {
        section(
            "Reactive Euler CJ detonation (1D fuel slab, fixed validation grid)",
            &mut timer,
        );
        let res = run_detonation(&device, &queue, DETONATION_GRID);
        println!(
            "N={} (fixed) | CJ Ma={:.3} p={:.3} theta={:.2} | measured speed={:.3} (rel_err={:+.2}%) | peak_p={:.3} (ratio={:.3}) | front {:.3}->{:.3} over t {:.3}->{:.3} | fuel_left={:.3} | sat={} | raw rho=[{:.3},{:.3}] p=[{:.3},{:.3}]",
            res.n,
            res.cj_mach,
            res.cj_pressure,
            res.cj_theta,
            res.measured_speed,
            res.speed_rel_err * 100.0,
            res.peak_pressure,
            res.peak_pressure_ratio,
            res.front_t1,
            res.front_t2,
            res.t1,
            res.t2,
            res.fuel_remaining_frac,
            res.saturated_cells,
            res.raw_rho.0,
            res.raw_rho.1,
            res.raw_p.0,
            res.raw_p.1
        );
    }

    if opts.cases.iter().any(|c| c == "sponge") {
        section(
            "Far-field sponge incident shock reflection (fixed validation grid)",
            &mut timer,
        );
        let res = run_sponge_reflection(&device, &queue, SPONGE_GRID);
        println!(
            "N={} (fixed) | idle_steps={} | wall_peak_pos={:.4} wall_peak_abs={:.4} | sponge_peak_pos={:.4} sponge_peak_abs={:.4} | relative_reflection={:.4}",
            res.n,
            res.idle_steps,
            res.wall_peak_pos,
            res.wall_peak_abs,
            res.sponge_peak_pos,
            res.sponge_peak_abs,
            res.relative_reflection
        );
    }

    if opts.cases.iter().any(|c| c == "fsi") {
        section(
            "Two-way FSI pinned rotor torque balance (fixed validation grid)",
            &mut timer,
        );
        let res = run_hinge_balance(&device, &queue, FSI_GRID);
        println!(
            "N={} (fixed) | frames={} blade={} dt={:.5} | omega mean={:.4} range=[{:.4},{:.4}] | torque_gpu={:+.6e} readback_torque={:+.6e} rel_err={:.5}% | total_angle={:+.2} deg",
            res.n,
            res.frames,
            res.blade_idx,
            res.dt_frame,
            res.mean_omega,
            res.omega_min,
            res.omega_max,
            res.final_torque_gpu,
            res.readback_torque,
            res.torque_rel_err * 100.0,
            res.total_angle_deg
        );
    }

    if opts.cases.iter().any(|c| c == "aero") {
        section(
            "Supersonic wedge drag vs control-volume momentum flux (fixed validation grid)",
            &mut timer,
        );
        let res = run_aero_momentum(&device, &queue, AERO_GRID);
        println!(
            "N={} (fixed) T={:.3} | raw Fx={:.5e} Fy={:.5e} | flux_in={:.5e} flux_out={:.5e} imbalance={:.5e} dP/dt={:.5e} | momentum balance={:.5e} rel_err={:.2}% | sat={}",
            res.n,
            res.total_time,
            res.raw_fx,
            res.raw_fy,
            res.flux_in,
            res.flux_out,
            res.flux_imbalance,
            res.dp_dt,
            res.balance_fx,
            res.rel_err * 100.0,
            res.saturated_cells
        );
    }

    if opts.cases.iter().any(|c| c == "dmr") {
        section(
            "Standard double Mach reflection (Mach 10, 60 deg shock) - BLOCKED (not run)",
            &mut timer,
        );
        let mach = 10.0_f64;
        let beta = 60.0_f64.to_radians();
        let p2 = P_AMB * oblique_post_shock_pressure_ratio(mach, beta, GAMMA);
        let rho2 = oblique_post_shock_rho(mach, beta, GAMMA);
        println!(
            "Post-shock state: p2={p2:.2} (p_inf={P_AMB:.3}, ratio={:.1}) | rho2={rho2:.3}",
            oblique_post_shock_pressure_ratio(mach, beta, GAMMA)
        );
        println!(
            "BLOCKED (not run): p2={p2:.2} exceeds solver P_MAX={P_MAX:.1} by {:.2}x; state clamps would truncate the shock state and destroy conservation.",
            p2 / f64::from(P_MAX)
        );
        println!(
            "Not run: solver domain is square [0,1]^2 vs classic [0,4]x[0,1]; follow-up requires lifting/validating state clamps before a standard DMR run (see TODO.md)."
        );
    }
}
