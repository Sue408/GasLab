use gaslab::config::{
    DEFAULT_WINDOW_HEIGHT, DEFAULT_WINDOW_WIDTH, FIXED_DT, PressureSolverKind, SimConfig,
    ViewLayoutState,
};
use gaslab::fluid::GpuFluid;
use gaslab::fluid::fields::{GridDims, SourceUniform, srgb_to_oklab};
use gaslab::fluid::solid::ShapeGpu;
use gaslab::gpu::profiler::{FrameTimingsMs, GpuProfiler};
use gaslab::layout::WorkspaceLayout;
use gaslab::render::Renderer;
use gaslab::render::panels::build_panel_uniforms;
use gaslab::scene::SceneObjects;
use gaslab::tool::ToolState;
use gaslab::ui;

const WARMUP_FRAMES: usize = 30;
const SAMPLE_FRAMES: usize = 120;
const SURFACE_W: u32 = DEFAULT_WINDOW_WIDTH as u32;
const SURFACE_H: u32 = DEFAULT_WINDOW_HEIGHT as u32;

struct BenchCase {
    name: &'static str,
    vel_n: u32,
    tracer_n: u32,
    solver: PressureSolverKind,
    substeps: u32,
    bloom: f32,
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n.is_multiple_of(2) {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    } else {
        vals[n / 2]
    }
}

fn mean(vals: &[f64]) -> f64 {
    vals.iter().sum::<f64>() / vals.len().max(1) as f64
}

fn summarize(samples: &[FrameTimingsMs], f: impl Fn(&FrameTimingsMs) -> f64) -> (f64, f64) {
    let mut vals: Vec<f64> = samples.iter().map(f).collect();
    (median(&mut vals), mean(&vals))
}

fn readback_f32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    count: usize,
) -> Vec<f32> {
    let bytes = (count * std::mem::size_of::<f32>()) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench-readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buf, 0, &staging, 0, bytes);
    queue.submit(std::iter::once(enc.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        tx.send(res).expect("channel send failed");
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().unwrap().unwrap();
    let view = slice.get_mapped_range().unwrap();
    let out = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
    drop(view);
    staging.unmap();
    out
}

fn run_case(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target_view: &wgpu::TextureView,
    case: &BenchCase,
) {
    let dims = GridDims::new(case.vel_n, case.tracer_n);
    let mut fluid = GpuFluid::new(device, dims);
    fluid.pressure_solver = case.solver;

    let mut renderer = Renderer::new(
        device,
        wgpu::TextureFormat::Bgra8Unorm,
        &fluid.buffers,
        &fluid.solid_uniform_buf,
        &fluid.boundary_uniform_buf,
    );
    let profiler = GpuProfiler::new(device, queue, case.substeps.max(1));

    let egui_ctx = egui::Context::default();
    let mut bench_ui = ui::state::UiState::default();
    ui::theme::apply_theme(&egui_ctx, bench_ui.color_scheme);
    let layout = WorkspaceLayout::compute(SURFACE_W as f32, SURFACE_H as f32);
    let views = ViewLayoutState::default();
    let mut sim = SimConfig {
        vel_grid: case.vel_n,
        tracer_grid: case.tracer_n,
        pressure_solver: case.solver,
        bloom: case.bloom,
        ..Default::default()
    };
    let mut tool = ToolState::default();
    let mut bench_scene = SceneObjects::default();
    let mut bench_projects = gaslab::project::ProjectStore::default();

    let shapes = [ShapeGpu::circle(0.62, 0.48, 0.09)];
    let cyan = srgb_to_oklab([98.0 / 255.0, 234.0 / 255.0, 211.0 / 255.0]);
    let src = SourceUniform {
        pos_uv: [0.30, 0.56],
        prev_uv: [0.27, 0.56],
        delta_uv: [0.03, -0.01],
        radius_uv: 0.045,
        strength: 0.85,
        color_oklab: cyan,
        mode: 1,
        dt: FIXED_DT,
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    fluid.write_solid_uniform(queue, FIXED_DT, 0.08, &shapes, None);
    fluid.write_step_uniforms(
        queue,
        FIXED_DT,
        sim.vorticity,
        sim.buoyancy,
        sim.temp_relax,
        src,
    );

    let panel_uniforms = build_panel_uniforms(
        &layout,
        &views,
        [dims.vel_n, dims.tracer_n],
        1.0,
        [0.30, 0.56],
        0.045,
        sim.refraction_pct / 100.0,
        sim.bloom,
        [0.38, 0.92, 0.83],
        0,
    );

    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(SURFACE_W as f32, SURFACE_H as f32),
        )),
        ..Default::default()
    };

    let bloom_active = case.bloom > 0.001;
    let mut samples = Vec::with_capacity(SAMPLE_FRAMES);

    for frame in 0..(WARMUP_FRAMES + SAMPLE_FRAMES) {
        let full_output = egui_ctx.run_ui(raw_input.clone(), |ui_ctx| {
            let _ = ui::build_ui(
                ui_ctx.ctx(),
                &layout,
                &mut sim,
                &views,
                &mut tool,
                &mut bench_scene,
                &mut bench_ui,
                &mut bench_projects,
                false,
                None,
                None,
                fluid.cached_stats(),
                60.0,
                0.0,
            );
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bench-frame-encoder"),
        });

        for s in 0..case.substeps {
            let ts = (frame >= WARMUP_FRAMES).then(|| profiler.step_writer(s));
            fluid.encode_step_profiled(&mut encoder, sim.vorticity, sim.buoyancy, true, ts);
        }

        let rts = (frame >= WARMUP_FRAMES).then(|| profiler.render_writer());
        let (extra_cmds, freed) = renderer.encode_frame_profiled(
            device,
            queue,
            &mut encoder,
            target_view,
            SURFACE_W,
            SURFACE_H,
            1.0,
            &panel_uniforms,
            fluid.vel_swap_index(),
            fluid.tracer_swap_index(),
            &egui_ctx,
            full_output,
            ui::theme::Palette::for_scheme(bench_ui.color_scheme).clear_color_wgpu(),
            rts,
        );

        if frame >= WARMUP_FRAMES {
            profiler.resolve(&mut encoder);
        }

        queue.submit(
            extra_cmds
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        renderer.free_textures(&freed);

        if frame >= WARMUP_FRAMES {
            let t = profiler.read_frame_sync(
                device,
                case.substeps,
                true,
                sim.buoyancy > 0.0,
                bloom_active,
            );
            samples.push(t);
        } else {
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
        }
    }

    // Read post-projection divergence at end of benchmark
    let u = readback_f32(device, queue, fluid.buffers.u.read(), dims.u_faces());
    let v = readback_f32(device, queue, fluid.buffers.v.read(), dims.v_faces());
    let s = readback_f32(
        device,
        queue,
        &fluid.buffers.solid_fraction,
        dims.vel_cells(),
    );
    let n = dims.vel_n as usize;
    let dx = dims.dx();
    let mut max_div = 0.0_f32;
    let mut sum_sq = 0.0_f64;
    let mut fluid_cells = 0usize;
    for j in 0..n {
        for i in 0..n {
            if s[j * n + i] >= 0.98 {
                continue;
            }
            let d = ((u[j * (n + 1) + i + 1] - u[j * (n + 1) + i])
                + (v[(j + 1) * n + i] - v[j * n + i]))
                / dx;
            max_div = max_div.max(d.abs());
            sum_sq += f64::from(d) * f64::from(d);
            fluid_cells += 1;
        }
    }
    let rms_div = (sum_sq / fluid_cells.max(1) as f64).sqrt();

    let (adv_med, adv_mean) = summarize(&samples, |t| t.advect_vel);
    let (frc_med, frc_mean) = summarize(&samples, |t| t.forces_solid);
    let (prs_med, prs_mean) = summarize(&samples, |t| t.pressure);
    let (scl_med, scl_mean) = summarize(&samples, |t| t.advect_scalars);
    let (cln_med, cln_mean) = summarize(&samples, |t| t.cleanup_stats);
    let (sim_med, sim_mean) = summarize(&samples, |t| t.sim_total);
    let (rnd_med, rnd_mean) = summarize(&samples, |t| t.render_panels_bloom);
    let (ui_med, ui_mean) = summarize(&samples, |t| t.ui_composite);
    let (tot_med, tot_mean) = summarize(&samples, |t| t.frame_total);

    let solver_desc = match case.solver {
        PressureSolverKind::Multigrid => {
            format!(
                "MG ({} lvls x {} V)",
                fluid.mg_level_count(),
                fluid.mg_vcycles()
            )
        }
        PressureSolverKind::Rbgs => format!("RB-SOR ({} iters)", fluid.rbgs_iters),
    };

    println!("\n=== {} ===", case.name);
    println!(
        "Config: VEL {} / TRACER {} | {} | substeps={} | FIXED_DT={:.5}s | bloom={:.2}",
        case.vel_n, case.tracer_n, solver_desc, case.substeps, FIXED_DT, case.bloom
    );
    println!("Stage (ms)             | Median  | Mean");
    println!("-----------------------+---------+--------");
    println!(
        "Velocity advection     | {:7.3} | {:7.3}",
        adv_med, adv_mean
    );
    println!(
        "Forces & soft solid    | {:7.3} | {:7.3}",
        frc_med, frc_mean
    );
    println!(
        "Pressure projection    | {:7.3} | {:7.3}",
        prs_med, prs_mean
    );
    println!(
        "Scalar advection (T+D) | {:7.3} | {:7.3}",
        scl_med, scl_mean
    );
    println!(
        "Solid cleanup & reduce | {:7.3} | {:7.3}",
        cln_med, cln_mean
    );
    println!(
        "Sim total              | {:7.3} | {:7.3}",
        sim_med, sim_mean
    );
    println!(
        "Render (HDR+Bloom+5V)  | {:7.3} | {:7.3}",
        rnd_med, rnd_mean
    );
    println!("UI composite (egui)    | {:7.3} | {:7.3}", ui_med, ui_mean);
    println!(
        "GPU frame total        | {:7.3} | {:7.3}",
        tot_med, tot_mean
    );
    println!(
        "Post-proj divergence   | max={:.5} | rms={:.5}",
        max_div, rms_div
    );
}

fn main() {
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

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gaslab-bench-device"),
        required_features: wgpu::Features::TIMESTAMP_QUERY,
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
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&Default::default());

    println!(
        "[GasLab Benchmark] Adapter: {} ({:?}, {:?}) | Surface: {}x{} Bgra8Unorm | Warmup: {} | Samples: {}",
        info.name,
        info.backend,
        info.device_type,
        SURFACE_W,
        SURFACE_H,
        WARMUP_FRAMES,
        SAMPLE_FRAMES
    );

    let cases = [
        BenchCase {
            name: "Default 512/1024 MG (2 substeps = 60fps @ 1x)",
            vel_n: 512,
            tracer_n: 1024,
            solver: PressureSolverKind::Multigrid,
            substeps: 2,
            bloom: 0.20,
        },
        BenchCase {
            name: "Default 512/1024 MG (1 substep = 120fps / single-step)",
            vel_n: 512,
            tracer_n: 1024,
            solver: PressureSolverKind::Multigrid,
            substeps: 1,
            bloom: 0.20,
        },
        BenchCase {
            name: "Baseline 512/1024 RB-SOR 64 iters (1 substep)",
            vel_n: 512,
            tracer_n: 1024,
            solver: PressureSolverKind::Rbgs,
            substeps: 1,
            bloom: 0.20,
        },
        BenchCase {
            name: "Light 256/512 MG (2 substeps = 60fps @ 1x)",
            vel_n: 256,
            tracer_n: 512,
            solver: PressureSolverKind::Multigrid,
            substeps: 2,
            bloom: 0.20,
        },
        BenchCase {
            name: "High 1024/2048 MG (1 substep)",
            vel_n: 1024,
            tracer_n: 2048,
            solver: PressureSolverKind::Multigrid,
            substeps: 1,
            bloom: 0.20,
        },
    ];

    for case in &cases {
        run_case(&device, &queue, &target_view, case);
    }
}
