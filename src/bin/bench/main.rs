mod metrics;
mod report;
mod runner;

use gaslab::config::{PressureSolverKind, SolverMode};
use gaslab::gpu::profiler::FrameTimingsMs;

use runner::{CaseConfig, CaseResult, SURFACE_H, SURFACE_W, Scenario};

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default)
}

fn print_stage(label: &str, frames: &[FrameTimingsMs], f: impl Fn(&FrameTimingsMs) -> f64) {
    let d = report::collect(frames, f);
    println!(
        "{label:<24} | med {:7.3} | p95 {:7.3} | p99 {:7.3} | max {:7.3} | mean {:7.3} | cv {:5.1}%",
        d.median, d.p95, d.p99, d.max, d.mean, d.cv_pct
    );
}

fn print_case(res: &CaseResult) {
    let c = &res.case;
    let (warmup, sample_frames) = (res.warmup_frames, res.sample_frames);
    println!("\n=== {} {} ===", c.id, c.name);
    let solver_desc = match c.solver_mode {
        SolverMode::Incompressible => match c.pressure_solver {
            PressureSolverKind::Multigrid => format!("MG ({} V-cycles)", c.vcycles.unwrap_or(4)),
            PressureSolverKind::Rbgs => "RB-SOR (64 iters)".to_owned(),
        },
        SolverMode::Compressible => "Compressible HLLC Euler".to_owned(),
    };
    println!(
        "Config: VEL {}/TRACER {} | mode={:?} | {} | substeps={} | bloom={:.2} | f16={} | rounds={} | warmup={} | samples/round={}",
        c.vel_n,
        c.tracer_n,
        c.solver_mode,
        solver_desc,
        c.substeps,
        c.bloom,
        c.tracer_f16,
        res.rounds,
        warmup,
        sample_frames
    );
    println!(
        "Stage (ms)               | median    | p95       | p99       | max       | mean      | cv"
    );
    println!(
        "-------------------------+-----------+-----------+-----------+-----------+-----------+--------"
    );
    print_stage("Velocity advection", &res.frames, |t| t.advect_vel);
    print_stage("Forces & soft solid", &res.frames, |t| t.forces_solid);
    if c.solver_mode == SolverMode::Compressible {
        print_stage("Euler RK2 (HLLC)", &res.frames, |t| t.euler_rk2);
        print_stage("Euler sync fields", &res.frames, |t| t.euler_sync);
    } else {
        print_stage("Pressure projection", &res.frames, |t| t.pressure);
    }
    print_stage("Scalar advection", &res.frames, |t| t.advect_scalars);
    print_stage("Cleanup & reduce", &res.frames, |t| t.cleanup_stats);
    print_stage("Sim total", &res.frames, |t| t.sim_total);
    print_stage("Render HDR", &res.frames, |t| t.render_hdr);
    print_stage("Render Bloom", &res.frames, |t| t.render_bloom);
    print_stage("Render main panel", &res.frames, |t| t.render_main_panel);
    print_stage("Render diag panels", &res.frames, |t| t.render_diag_panels);
    print_stage("Render UI (egui)", &res.frames, |t| t.render_ui);
    print_stage("Render total", &res.frames, |t| {
        t.render_panels_bloom + t.ui_composite
    });
    print_stage("GPU frame total", &res.frames, |t| t.frame_total);

    println!(
        "Round medians (frame_total ms): {:?}",
        res.round_total_medians
            .iter()
            .map(|v| (v * 1000.0).round() / 1000.0)
            .collect::<Vec<_>>()
    );
    println!(
        "Round medians ({}, ms): {:?}",
        if c.solver_mode == SolverMode::Compressible {
            "euler"
        } else {
            "pressure"
        },
        res.round_pressure_medians
            .iter()
            .map(|v| (v * 1000.0).round() / 1000.0)
            .collect::<Vec<_>>()
    );
    println!(
        "Wall ms/frame incl. sync/readback: {:?}",
        res.round_wall_ms_per_frame
            .iter()
            .map(|v| (v * 1000.0).round() / 1000.0)
            .collect::<Vec<_>>()
    );
    println!(
        "Frame budget fit (GPU frame_total <= 1000/FPS): {}",
        report::target_budget_fit(&res.frames)
    );

    let m = &res.metrics;
    println!(
        "Stats: max_speed={:.4} max_pressure={:.4} mean_p={:.4} max_vort={:.3} temp=[{:.3},{:.3}] max_smoke={:.3}",
        m.stats.max_speed,
        m.stats.max_pressure,
        m.stats.mean_p,
        m.stats.max_vort,
        m.stats.min_temp,
        m.stats.max_temp,
        m.stats.max_smoke
    );
    println!(
        "Geometry: vel_n={} tracer_n={} fluid_cells={} solid_cells={}",
        c.vel_n, c.tracer_n, m.fluid_cells, m.solid_cells
    );
    if let Some(cm) = &m.comp {
        println!(
            "Compressible: euler_substeps={} dt_sub={:.6} max_wave_speed={:.4} max_CFL={:.4} mass={:.6} energy={:.6} rho_raw=[{:.4},{:.4}] p_raw=[{:.4},{:.4}] sat(rho={},p={},vel={}) clamps(rho={:.0},p={:.0},vel={:.0})",
            cm.euler_substeps,
            cm.dt_sub,
            cm.max_wave_speed,
            cm.max_cfl,
            cm.mass,
            cm.total_energy,
            cm.rho_raw_min,
            cm.rho_raw_max,
            cm.p_raw_min,
            cm.p_raw_max,
            cm.rho_saturated_cells,
            cm.p_saturated_cells,
            cm.vel_saturated_cells,
            m.stats.euler_rho_clamps,
            m.stats.euler_pressure_clamps,
            m.stats.euler_velocity_clamps
        );
    } else {
        println!(
            "Incompressible: max_cell_speed={:.4} kinetic_energy={:.6} tracer_mass={:.6} post_div_max={:.5} post_div_rms={:.6}",
            m.max_cell_speed, m.kinetic_energy, m.tracer_mass, m.div_max, m.div_rms
        );
        println!(
            "End-state saturation (snapshot): temp={} fuel={} smoke={} speed_faces={}",
            m.temp_saturated_cells,
            m.fuel_saturated_cells,
            m.smoke_saturated_cells,
            m.speed_saturated_faces
        );
    }
    let _ = &res.stats;
}

fn rel_diff(a: &(Vec<f32>, Vec<f32>), b: &(Vec<f32>, Vec<f32>)) -> (f64, f64) {
    let mut diff_sq = 0.0_f64;
    let mut norm_sq = 0.0_f64;
    let mut max_abs = 0.0_f64;
    for (x, y) in a.0.iter().zip(b.0.iter()).chain(a.1.iter().zip(b.1.iter())) {
        let d = f64::from(x - y);
        diff_sq += d * d;
        norm_sq += f64::from(*y) * f64::from(*y);
        max_abs = max_abs.max(d.abs());
    }
    ((diff_sq / norm_sq.max(1e-12)).sqrt(), max_abs)
}

fn pixel_diff(a: &[u8], b: &[u8]) -> (f64, u8, f64) {
    let len = a.len().min(b.len());
    if len == 0 {
        return (0.0, 0, 0.0);
    }
    let mut sum = 0u64;
    let mut max = 0u8;
    let mut changed = 0usize;
    for (x, y) in a[..len].iter().zip(&b[..len]) {
        let d = x.abs_diff(*y);
        sum += u64::from(d);
        max = max.max(d);
        if d > 8 {
            changed += 1;
        }
    }
    (
        sum as f64 / len as f64,
        max,
        100.0 * changed as f64 / len as f64,
    )
}

fn main() {
    let rounds = env_usize("GASLAB_BENCH_ROUNDS", 5);
    let warmup = env_usize("GASLAB_BENCH_WARMUP", 30);
    let sample_frames = env_usize("GASLAB_BENCH_FRAMES", 120);
    let sweep_rounds = env_usize("GASLAB_BENCH_SWEEP_ROUNDS", 3);

    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .expect("GPU adapter required for benchmark");

    let info = adapter.get_info();
    assert!(
        adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY),
        "GPU adapter {} ({:?}) does not support TIMESTAMP_QUERY",
        info.name,
        info.backend
    );
    let f16_available = adapter.features().contains(wgpu::Features::SHADER_F16);
    let mut required_features = wgpu::Features::TIMESTAMP_QUERY;
    if f16_available {
        required_features |= wgpu::Features::SHADER_F16;
    }

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gaslab-bench-device"),
        required_features,
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .expect("failed to create benchmark device");

    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench-target"),
        size: wgpu::Extent3d {
            width: SURFACE_W,
            height: SURFACE_H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&Default::default());

    println!("[GasLab M0 Benchmark]");
    println!(
        "Adapter: {} ({:?}, {:?}) | vendor={:#x} device={:#x} | driver={} {} | backend={:?}",
        info.name,
        info.backend,
        info.device_type,
        info.vendor,
        info.device,
        info.driver,
        info.driver_info,
        info.backend
    );
    println!(
        "Surface: {}x{} Bgra8Unorm | rounds={} | warmup={} | samples/round={} | sweep_rounds={} | SHADER_F16={} | GPU sync readback per sampled frame",
        SURFACE_W, SURFACE_H, rounds, warmup, sample_frames, sweep_rounds, f16_available
    );
    println!(
        "Note: timestamps are GPU pass durations. Wall ms/frame includes profiler/readback sync and is not an unconstrained present cadence."
    );

    let cases = vec![
        CaseConfig {
            id: "C1",
            name: "Default 512/1024 incompressible MG (2 substeps, bloom on)",
            vel_n: 512,
            tracer_n: 1024,
            solver_mode: SolverMode::Incompressible,
            pressure_solver: PressureSolverKind::Multigrid,
            substeps: 2,
            bloom: 0.20,
            vcycles: None,
            scenario: Scenario::IncompressiblePaint,
            frame_override: None,
            tracer_f16: false,
        },
        CaseConfig {
            id: "C1b",
            name: "Default 512/1024 incompressible MG (1 substep)",
            vel_n: 512,
            tracer_n: 1024,
            solver_mode: SolverMode::Incompressible,
            pressure_solver: PressureSolverKind::Multigrid,
            substeps: 1,
            bloom: 0.20,
            vcycles: None,
            scenario: Scenario::IncompressiblePaint,
            frame_override: None,
            tracer_f16: false,
        },
        CaseConfig {
            id: "C1r",
            name: "Legacy 512/1024 incompressible RB-SOR 64 iters (1 substep)",
            vel_n: 512,
            tracer_n: 1024,
            solver_mode: SolverMode::Incompressible,
            pressure_solver: PressureSolverKind::Rbgs,
            substeps: 1,
            bloom: 0.20,
            vcycles: None,
            scenario: Scenario::IncompressiblePaint,
            frame_override: None,
            tracer_f16: false,
        },
        CaseConfig {
            id: "C3",
            name: "512/1024 incompressible solids + emitters (1 substep)",
            vel_n: 512,
            tracer_n: 1024,
            solver_mode: SolverMode::Incompressible,
            pressure_solver: PressureSolverKind::Multigrid,
            substeps: 1,
            bloom: 0.20,
            vcycles: None,
            scenario: Scenario::IncompressibleSolidEmitters,
            frame_override: None,
            tracer_f16: false,
        },
        CaseConfig {
            id: "C2",
            name: "Optional high 1024/2048 incompressible MG (1 substep)",
            vel_n: 1024,
            tracer_n: 2048,
            solver_mode: SolverMode::Incompressible,
            pressure_solver: PressureSolverKind::Multigrid,
            substeps: 1,
            bloom: 0.20,
            vcycles: None,
            scenario: Scenario::IncompressiblePaint,
            frame_override: None,
            tracer_f16: false,
        },
        CaseConfig {
            id: "C4",
            name: "256/512 compressible closed-chamber blast (long horizon, 1 outer step)",
            vel_n: 256,
            tracer_n: 512,
            solver_mode: SolverMode::Compressible,
            pressure_solver: PressureSolverKind::Multigrid,
            substeps: 1,
            bloom: 0.20,
            vcycles: None,
            scenario: Scenario::CompressibleBlast,
            frame_override: Some((60, 840)),
            tracer_f16: false,
        },
        CaseConfig {
            id: "C5",
            name: "256/512 compressible steady nozzle, wind tunnel (1 outer step)",
            vel_n: 256,
            tracer_n: 512,
            solver_mode: SolverMode::Compressible,
            pressure_solver: PressureSolverKind::Multigrid,
            substeps: 1,
            bloom: 0.20,
            vcycles: None,
            scenario: Scenario::CompressibleNozzle,
            frame_override: None,
            tracer_f16: false,
        },
        CaseConfig {
            id: "C6",
            name: "512/1024 incompressible MG (2 substeps, bloom off)",
            vel_n: 512,
            tracer_n: 1024,
            solver_mode: SolverMode::Incompressible,
            pressure_solver: PressureSolverKind::Multigrid,
            substeps: 2,
            bloom: 0.0,
            vcycles: None,
            scenario: Scenario::IncompressiblePaint,
            frame_override: None,
            tracer_f16: false,
        },
        CaseConfig {
            id: "C7",
            name: "512/1024 paused frame (reduce + render, 0 substeps)",
            vel_n: 512,
            tracer_n: 1024,
            solver_mode: SolverMode::Incompressible,
            pressure_solver: PressureSolverKind::Multigrid,
            substeps: 0,
            bloom: 0.20,
            vcycles: None,
            scenario: Scenario::Paused,
            frame_override: None,
            tracer_f16: false,
        },
        CaseConfig {
            id: "C0",
            name: "Light 256/512 incompressible MG (2 substeps)",
            vel_n: 256,
            tracer_n: 512,
            solver_mode: SolverMode::Incompressible,
            pressure_solver: PressureSolverKind::Multigrid,
            substeps: 2,
            bloom: 0.20,
            vcycles: None,
            scenario: Scenario::IncompressiblePaint,
            frame_override: None,
            tracer_f16: false,
        },
        CaseConfig {
            id: "C1f",
            name: "Default 512/1024 incompressible MG (2 substeps, bloom on, f16 tracer)",
            vel_n: 512,
            tracer_n: 1024,
            solver_mode: SolverMode::Incompressible,
            pressure_solver: PressureSolverKind::Multigrid,
            substeps: 2,
            bloom: 0.20,
            vcycles: None,
            scenario: Scenario::IncompressiblePaint,
            frame_override: None,
            tracer_f16: true,
        },
        CaseConfig {
            id: "C3f",
            name: "512/1024 incompressible solids + emitters (1 substep, f16 tracer)",
            vel_n: 512,
            tracer_n: 1024,
            solver_mode: SolverMode::Incompressible,
            pressure_solver: PressureSolverKind::Multigrid,
            substeps: 1,
            bloom: 0.20,
            vcycles: None,
            scenario: Scenario::IncompressibleSolidEmitters,
            frame_override: None,
            tracer_f16: true,
        },
        CaseConfig {
            id: "C5s",
            name: "256/512 compressible nozzle + smoke tracer (1 outer step, f32)",
            vel_n: 256,
            tracer_n: 512,
            solver_mode: SolverMode::Compressible,
            pressure_solver: PressureSolverKind::Multigrid,
            substeps: 1,
            bloom: 0.20,
            vcycles: None,
            scenario: Scenario::CompressibleNozzleSmoke,
            frame_override: None,
            tracer_f16: false,
        },
        CaseConfig {
            id: "C5sf",
            name: "256/512 compressible nozzle + smoke tracer (1 outer step, f16)",
            vel_n: 256,
            tracer_n: 512,
            solver_mode: SolverMode::Compressible,
            pressure_solver: PressureSolverKind::Multigrid,
            substeps: 1,
            bloom: 0.20,
            vcycles: None,
            scenario: Scenario::CompressibleNozzleSmoke,
            frame_override: None,
            tracer_f16: true,
        },
    ];

    if !f16_available {
        println!("\nNOTE: adapter does not expose SHADER_F16; f16 cases are skipped.");
    }
    let mut all_results: Vec<CaseResult> = Vec::new();
    let mut frame_pixels: std::collections::HashMap<&'static str, Vec<u8>> =
        std::collections::HashMap::new();
    for case in cases {
        if case.tracer_f16 && !f16_available {
            continue;
        }
        let case_id = case.id;
        let res = runner::run_case(
            &device,
            &queue,
            &target_view,
            case,
            rounds,
            warmup,
            sample_frames,
            false,
        );
        print_case(&res);
        frame_pixels.insert(
            case_id,
            metrics::read_target_bgra(&device, &queue, &target_tex, SURFACE_W, SURFACE_H),
        );
        all_results.push(res);
    }

    println!("\n=== f16 tracer vs f32 (same scenario; final rendered frame BGRA + end-state) ===");
    for (base_id, f16_id) in [("C1", "C1f"), ("C3", "C3f"), ("C5s", "C5sf")] {
        let (Some(base), Some(f16)) = (
            all_results.iter().find(|r| r.case.id == base_id),
            all_results.iter().find(|r| r.case.id == f16_id),
        ) else {
            continue;
        };
        let (Some(px_a), Some(px_b)) = (frame_pixels.get(base_id), frame_pixels.get(f16_id)) else {
            continue;
        };
        let (mean_abs, max_abs, pct_gt8) = pixel_diff(px_a, px_b);
        let mass_rel = |a: f64, b: f64| {
            if a.abs() > 1e-12 {
                (b - a).abs() / a.abs()
            } else {
                b.abs()
            }
        };
        let smoke_rel = mass_rel(
            f64::from(base.stats.max_smoke),
            f64::from(f16.stats.max_smoke),
        );
        println!(
            "{base_id} vs {f16_id}: pixels mean_abs={:.3}/255 max_abs={}/255 channels>8/255={:.4}% | tracer_mass f32={:.6} f16={:.6} rel={:.4}% | max_smoke f32={:.6} f16={:.6} rel={:.4}% | div_rms f32={:.6} f16={:.6}",
            mean_abs,
            max_abs,
            pct_gt8,
            base.metrics.tracer_mass,
            f16.metrics.tracer_mass,
            100.0 * mass_rel(base.metrics.tracer_mass, f16.metrics.tracer_mass),
            base.stats.max_smoke,
            f16.stats.max_smoke,
            100.0 * smoke_rel,
            base.metrics.div_rms,
            f16.metrics.div_rms,
        );
    }

    println!("\n=== Pressure V-cycle sweep: 512/1024 incompressible MG, 1 substep, bloom 0.20 ===");
    println!(
        "Reference = 8 V-cycles; velocity differences are relative L2 and max abs vs 8-cycle final field."
    );
    let sweep_cycles = [1u32, 2, 4, 8];
    let mut sweep_results: Vec<CaseResult> = Vec::new();
    for cycles in sweep_cycles {
        let case = CaseConfig {
            id: "PS",
            name: "Pressure V-cycle sweep",
            vel_n: 512,
            tracer_n: 1024,
            solver_mode: SolverMode::Incompressible,
            pressure_solver: PressureSolverKind::Multigrid,
            substeps: 1,
            bloom: 0.20,
            vcycles: Some(cycles),
            scenario: Scenario::IncompressiblePaint,
            frame_override: None,
            tracer_f16: false,
        };
        let res = runner::run_case(
            &device,
            &queue,
            &target_view,
            case,
            sweep_rounds,
            warmup,
            sample_frames,
            true,
        );
        println!(
            "PS{} ({} V-cycles): pressure med={:.3} ms p95={:.3} | frame_total med={:.3} ms | div_rms={:.6} div_max={:.5}",
            cycles,
            cycles,
            report::collect(&res.frames, |t| t.pressure).median,
            report::collect(&res.frames, |t| t.pressure).p95,
            report::collect(&res.frames, |t| t.frame_total).median,
            res.metrics.div_rms,
            res.metrics.div_max,
        );
        sweep_results.push(res);
    }
    let reference_uv = sweep_results
        .last()
        .and_then(|r| r.final_uv.as_ref())
        .expect("8-cycle sweep reference fields must be collected");
    println!("\nSweep comparison:");
    println!(
        "cycles | pressure_med_ms | pressure_p95_ms | frame_med_ms | div_rms   | div_max   | vel_rel_l2_vs_8 | vel_max_abs_vs_8"
    );
    println!(
        "-------+-----------------+------------------+--------------+-----------+-----------+-----------------+-----------------"
    );
    for res in &sweep_results {
        let cycles = res.case.vcycles.unwrap_or(0);
        let p = report::collect(&res.frames, |t| t.pressure);
        let ft = report::collect(&res.frames, |t| t.frame_total);
        let (rel_l2, max_abs) =
            rel_diff(res.final_uv.as_ref().expect("sweep fields"), reference_uv);
        println!(
            "{cycles:>6} | {:>15.3} | {:>16.3} | {:>12.3} | {:>9.6} | {:>9.5} | {:>15.6} | {:>15.6}",
            p.median, p.p95, ft.median, res.metrics.div_rms, res.metrics.div_max, rel_l2, max_abs
        );
    }
}
