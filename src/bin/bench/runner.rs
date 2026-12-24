use std::time::Instant;

use gaslab::config::{
    DEFAULT_WINDOW_HEIGHT, DEFAULT_WINDOW_WIDTH, FIXED_DT, PressureSolverKind, SimConfig,
    SolverMode, ViewLayoutState,
};
use gaslab::fluid::GpuFluid;
use gaslab::fluid::boundary::BoundaryConfig;
use gaslab::fluid::emitter::EmitterGpu;
use gaslab::fluid::fields::{GridDims, SimStats, SourceUniform, srgb_to_oklab};
use gaslab::fluid::solid::ShapeGpu;
use gaslab::gpu::profiler::{FrameTimingsMs, GpuProfiler};
use gaslab::layout::WorkspaceLayout;
use gaslab::project::ProjectStore;
use gaslab::render::Renderer;
use gaslab::render::panels::build_panel_uniforms;
use gaslab::scene::SceneObjects;
use gaslab::tool::ToolState;
use gaslab::ui;

use crate::metrics::{self, SnapshotMetrics};
use crate::report;

pub const SURFACE_W: u32 = DEFAULT_WINDOW_WIDTH as u32;
pub const SURFACE_H: u32 = DEFAULT_WINDOW_HEIGHT as u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scenario {
    IncompressiblePaint,
    IncompressibleSolidEmitters,
    CompressibleBlast,
    CompressibleNozzle,
    CompressibleNozzleSmoke,
    Paused,
}

#[derive(Debug, Clone, Copy)]
pub struct CaseConfig {
    pub id: &'static str,
    pub name: &'static str,
    pub vel_n: u32,
    pub tracer_n: u32,
    pub solver_mode: SolverMode,
    pub pressure_solver: PressureSolverKind,
    pub substeps: u32,
    pub bloom: f32,
    pub vcycles: Option<u32>,
    pub scenario: Scenario,
    pub frame_override: Option<(usize, usize)>,
    pub tracer_f16: bool,
}

pub struct CaseResult {
    pub case: CaseConfig,
    pub rounds: usize,
    pub warmup_frames: usize,
    pub sample_frames: usize,
    pub frames: Vec<FrameTimingsMs>,
    pub round_total_medians: Vec<f64>,
    pub round_pressure_medians: Vec<f64>,
    pub round_wall_ms_per_frame: Vec<f64>,
    pub metrics: SnapshotMetrics,
    pub stats: SimStats,
    pub final_uv: Option<(Vec<f32>, Vec<f32>)>,
}

fn scenario_boundary(scenario: Scenario) -> BoundaryConfig {
    match scenario {
        Scenario::CompressibleNozzle | Scenario::CompressibleNozzleSmoke => {
            BoundaryConfig::wind_tunnel(1.0)
        }
        Scenario::IncompressibleSolidEmitters => BoundaryConfig::closed(),
        _ => BoundaryConfig::closed(),
    }
}

fn scenario_params(scenario: Scenario, sim: &SimConfig) -> (f32, f32, f32) {
    match scenario {
        Scenario::CompressibleBlast
        | Scenario::CompressibleNozzle
        | Scenario::CompressibleNozzleSmoke => (0.0, 0.0, 0.0),
        _ => (sim.vorticity, sim.buoyancy, sim.temp_relax),
    }
}

/// Writes per-frame uniforms/inputs for a scenario; returns whether a transient
/// mouse-style source is active this frame.
fn apply_scenario(
    fluid: &mut GpuFluid,
    queue: &wgpu::Queue,
    scenario: Scenario,
    frame: usize,
    sim: &SimConfig,
) -> bool {
    let (vort_eps, buoyancy, temp_relax) = scenario_params(scenario, sim);
    let idle = SourceUniform {
        ..Default::default()
    };
    match scenario {
        Scenario::IncompressiblePaint => {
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
                ..Default::default()
            };
            let shapes = [ShapeGpu::circle(0.62, 0.48, 0.09)];
            fluid.write_solid_uniform(queue, FIXED_DT, 0.08, &shapes, None);
            fluid.write_step_uniforms(queue, FIXED_DT, vort_eps, buoyancy, temp_relax, src);
            true
        }
        Scenario::IncompressibleSolidEmitters => {
            let phase = frame as f32 * 0.035;
            let mut mover = ShapeGpu::circle(0.36 + 0.10 * phase.sin(), 0.56, 0.07);
            mover.set_velocity([0.07, 0.0]);
            let shapes = [
                mover,
                ShapeGpu::rect_rotated(0.66, 0.42, 0.09, 0.025, 0.35),
                ShapeGpu::capsule([0.24, 0.74], [0.36, 0.82], 0.028),
            ];
            let cyan = srgb_to_oklab([98.0 / 255.0, 234.0 / 255.0, 211.0 / 255.0]);
            let emitters = [
                EmitterGpu::fuel_jet([0.50, 0.80], [0.0, -1.0], 0.75, 0.035, 0.90),
                EmitterGpu::thermal([0.50, 0.72], 0.030, 1.20),
                EmitterGpu::smoke_jet([0.24, 0.32], [1.0, 0.0], 0.50, 0.030, 0.80, cyan),
            ];
            fluid.write_solid_uniform(queue, FIXED_DT, 0.04, &shapes, None);
            fluid.write_emitter_uniform(queue, FIXED_DT, &emitters);
            fluid.write_step_uniforms(queue, FIXED_DT, vort_eps, buoyancy, temp_relax, idle);
            false
        }
        Scenario::CompressibleBlast => {
            fluid.write_solid_uniform(queue, FIXED_DT, 0.02, &[], None);
            let src = if frame == 0 {
                SourceUniform {
                    pos_uv: [0.50, 0.50],
                    prev_uv: [0.50, 0.50],
                    radius_uv: 0.06,
                    strength: 2.0,
                    mode: 4,
                    dt: FIXED_DT * 4.0,
                    ..Default::default()
                }
            } else {
                idle
            };
            fluid.write_step_uniforms(queue, FIXED_DT, vort_eps, buoyancy, temp_relax, src);
            frame == 0
        }
        Scenario::CompressibleNozzle => {
            let shapes = [
                ShapeGpu::rect_from_corners([0.0, 0.0], [0.44, 0.24]),
                ShapeGpu::rect_from_corners([0.0, 0.76], [0.44, 1.0]),
                ShapeGpu::capsule([0.14, 0.26], [0.34, 0.40], 0.045),
                ShapeGpu::capsule([0.14, 0.74], [0.34, 0.60], 0.045),
                ShapeGpu::capsule([0.34, 0.40], [0.56, 0.30], 0.045),
                ShapeGpu::capsule([0.34, 0.60], [0.56, 0.70], 0.045),
            ];
            fluid.write_solid_uniform(queue, FIXED_DT, 0.02, &shapes, None);
            fluid.write_step_uniforms(queue, FIXED_DT, vort_eps, buoyancy, temp_relax, idle);
            false
        }
        Scenario::CompressibleNozzleSmoke => {
            let shapes = [
                ShapeGpu::rect_from_corners([0.0, 0.0], [0.44, 0.24]),
                ShapeGpu::rect_from_corners([0.0, 0.76], [0.44, 1.0]),
                ShapeGpu::capsule([0.14, 0.26], [0.34, 0.40], 0.045),
                ShapeGpu::capsule([0.14, 0.74], [0.34, 0.60], 0.045),
                ShapeGpu::capsule([0.34, 0.40], [0.56, 0.30], 0.045),
                ShapeGpu::capsule([0.34, 0.60], [0.56, 0.70], 0.045),
            ];
            let smoke =
                EmitterGpu::smoke([0.18, 0.50], 0.035, 0.90, srgb_to_oklab([0.45, 0.78, 1.0]));
            fluid.write_solid_uniform(queue, FIXED_DT, 0.02, &shapes, None);
            fluid.write_emitter_uniform(queue, FIXED_DT, &[smoke]);
            fluid.write_step_uniforms(queue, FIXED_DT, vort_eps, buoyancy, temp_relax, idle);
            false
        }
        Scenario::Paused => {
            fluid.write_solid_uniform(queue, FIXED_DT, 0.08, &[], None);
            fluid.write_step_uniforms(queue, FIXED_DT, vort_eps, buoyancy, temp_relax, idle);
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_case(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target_view: &wgpu::TextureView,
    case: CaseConfig,
    rounds: usize,
    warmup_frames: usize,
    sample_frames: usize,
    collect_fields: bool,
) -> CaseResult {
    let (warmup_frames, sample_frames) = case
        .frame_override
        .unwrap_or((warmup_frames, sample_frames));
    let dims = GridDims::new(case.vel_n, case.tracer_n);
    let mut fluid = GpuFluid::new(device, dims);
    fluid.solver_mode = case.solver_mode;
    fluid.pressure_solver = case.pressure_solver;
    if let Some(vcycles) = case.vcycles {
        fluid.set_mg_vcycles(vcycles);
    }
    if case.tracer_f16 {
        assert!(
            fluid.f16_supported(),
            "bench f16 case requires adapter SHADER_F16 support"
        );
        let mut enc = device.create_command_encoder(&Default::default());
        fluid.set_tracer_f16(&mut enc, true);
        queue.submit(std::iter::once(enc.finish()));
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
    }
    fluid.boundary = scenario_boundary(case.scenario);
    fluid.write_boundary_uniform(queue, None, None);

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
    let sim = SimConfig {
        vel_grid: case.vel_n,
        tracer_grid: case.tracer_n,
        solver_mode: case.solver_mode,
        pressure_solver: case.pressure_solver,
        bloom: case.bloom,
        ..Default::default()
    };
    let tool = ToolState::default();
    let bench_scene = SceneObjects::default();
    let bench_projects = ProjectStore::default();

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
        if case.tracer_f16 { 1024 } else { 0 },
        0.0,
        0.0,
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

    let mut frames = Vec::with_capacity(rounds * sample_frames);
    let mut round_total_medians = Vec::with_capacity(rounds);
    let mut round_pressure_medians = Vec::with_capacity(rounds);
    let mut round_wall_ms_per_frame = Vec::with_capacity(rounds);
    let mut metrics = SnapshotMetrics::default();
    let mut stats = SimStats::default();
    let mut final_uv = None;

    for round in 0..rounds {
        if round > 0 {
            let mut enc = device.create_command_encoder(&Default::default());
            fluid.reset(&mut enc);
            queue.submit(std::iter::once(enc.finish()));
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            fluid.boundary = scenario_boundary(case.scenario);
            fluid.write_boundary_uniform(queue, None, None);
        }

        let mut round_frames = Vec::with_capacity(sample_frames);
        let started = Instant::now();
        for frame in 0..(warmup_frames + sample_frames) {
            let sampling = frame >= warmup_frames;
            let cached_stats = fluid.cached_stats();
            let full_output = egui_ctx.run_ui(raw_input.clone(), |ui_ctx| {
                let _ = ui::build_ui(
                    ui_ctx.ctx(),
                    &layout,
                    &sim,
                    &views,
                    &tool,
                    &bench_scene,
                    &mut bench_ui,
                    &bench_projects,
                    false,
                    None,
                    None,
                    None,
                    cached_stats,
                    60.0,
                    0.0,
                );
            });

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-frame-encoder"),
            });
            let source_active = apply_scenario(&mut fluid, queue, case.scenario, frame, &sim);
            if case.scenario == Scenario::Paused {
                let ts = sampling.then(|| profiler.step_writer(0));
                fluid.encode_reduce_profiled(&mut encoder, ts);
            } else {
                let (_, buoyancy, _) = scenario_params(case.scenario, &sim);
                for s in 0..case.substeps {
                    let ts = sampling.then(|| profiler.step_writer(s));
                    fluid.encode_step_profiled(
                        &mut encoder,
                        sim.vorticity,
                        buoyancy,
                        source_active,
                        ts,
                    );
                }
            }
            if sampling {
                fluid.schedule_stats_copy(&mut encoder);
            }

            let rts = sampling.then(|| profiler.render_writer());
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
                ui::theme::Palette::for_scheme(bench_ui.color_scheme).clear_color_wgpu(false),
                None,
                None,
                rts,
            );
            if sampling {
                profiler.resolve(&mut encoder);
            }
            queue.submit(
                extra_cmds
                    .into_iter()
                    .chain(std::iter::once(encoder.finish())),
            );
            renderer.free_textures(&freed);

            if sampling {
                fluid.begin_stats_map();
                let (_, has_buoyancy, _) = scenario_params(case.scenario, &sim);
                let sources_active = fluid.sources_pass_active(source_active);
                let t = profiler.read_frame_sync(
                    device,
                    case.substeps,
                    case.solver_mode,
                    sources_active,
                    has_buoyancy > 0.0,
                    bloom_active,
                    case.scenario == Scenario::Paused,
                );
                fluid.poll_stats(device);
                round_frames.push(t);
                frames.push(t);
            } else {
                let _ = device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                });
            }
        }
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        fluid.poll_stats(device);

        let total_dist = report::collect(&round_frames, |t| t.frame_total);
        let pressure_dist =
            report::collect(&round_frames, |t| t.pressure + t.euler_rk2 + t.euler_sync);
        round_total_medians.push(total_dist.median);
        round_pressure_medians.push(pressure_dist.median);
        round_wall_ms_per_frame.push(elapsed_ms / (warmup_frames + sample_frames).max(1) as f64);

        if round + 1 == rounds {
            stats = fluid.cached_stats();
            metrics = metrics::snapshot(device, queue, &fluid);
            if collect_fields {
                final_uv = Some(metrics::read_uv(device, queue, &fluid));
            }
        }
    }

    CaseResult {
        case,
        rounds,
        warmup_frames,
        sample_frames,
        frames,
        round_total_medians,
        round_pressure_medians,
        round_wall_ms_per_frame,
        metrics,
        stats,
        final_uv,
    }
}
