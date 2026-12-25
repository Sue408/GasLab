use std::time::Instant;

use gaslab::config::{
    CanvasStyle, DEFAULT_WINDOW_HEIGHT, DEFAULT_WINDOW_WIDTH, FIXED_DT, PivStyle,
    PressureSolverKind, SimConfig, SolverMode, ToneMapKind, ViewKind, ViewLayoutState,
};
use gaslab::fluid::GpuFluid;
use gaslab::fluid::boundary::BoundaryConfig;
use gaslab::fluid::emitter::EmitterGpu;
use gaslab::fluid::fields::{GridDims, SimStats, SourceUniform, srgb_to_oklab};
use gaslab::fluid::forces::SolidForceGpu;
use gaslab::fluid::rigid_body::step_rigid_bodies;
use gaslab::fluid::solid::ShapeGpu;
use gaslab::gpu::profiler::{FrameTimingsMs, GpuProfiler, RenderPassActivity};
use gaslab::input::CanvasInputState;
use gaslab::layout::WorkspaceLayout;
use gaslab::presets::PresetId;
use gaslab::project::ProjectStore;
use gaslab::render::Renderer;
use gaslab::render::panels::build_panel_uniforms;
use gaslab::render::particles::PivFrameConfig;
use gaslab::render::radiance::GiFrameConfig;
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
    IncompressibleFsiRotor,
    CompressibleScramjet,
    CompressibleRde,
    CompressibleSponge,
    Paused,
}

#[derive(Debug, Clone, Copy)]
pub struct RenderCaseConfig {
    pub canvas_style: CanvasStyle,
    pub tone_map: ToneMapKind,
    pub gi_enabled: bool,
    pub gi_chamber_light: f32,
    pub gi_shadow_depth: f32,
    pub gi_fire_gain: f32,
    pub piv_enabled: bool,
    pub piv_count_k: u32,
    pub piv_trail: f32,
    pub piv_inertia: f32,
    pub piv_style: PivStyle,
    pub lic_strength: f32,
    pub approx_hdr_half_res: bool,
}

impl Default for RenderCaseConfig {
    fn default() -> Self {
        let sim = SimConfig::default();
        Self {
            canvas_style: sim.canvas_style,
            tone_map: sim.tone_map,
            gi_enabled: sim.gi_enabled,
            gi_chamber_light: sim.gi_chamber_light,
            gi_shadow_depth: sim.gi_shadow_depth,
            gi_fire_gain: sim.gi_fire_gain,
            piv_enabled: sim.piv_enabled,
            piv_count_k: sim.piv_count_k,
            piv_trail: sim.piv_trail,
            piv_inertia: sim.piv_inertia,
            piv_style: sim.piv_style,
            lic_strength: sim.lic_strength,
            approx_hdr_half_res: sim.approx_hdr_half_res,
        }
    }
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
    pub render: RenderCaseConfig,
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
    pub force_readout: Option<SolidForceGpu>,
}

fn scenario_boundary(scenario: Scenario) -> BoundaryConfig {
    match scenario {
        Scenario::CompressibleNozzle | Scenario::CompressibleNozzleSmoke => {
            BoundaryConfig::wind_tunnel(1.0)
        }
        Scenario::IncompressibleFsiRotor => BoundaryConfig::wind_tunnel(1.20),
        Scenario::CompressibleScramjet => BoundaryConfig::wind_tunnel_mach(2.1),
        Scenario::CompressibleRde | Scenario::CompressibleSponge => BoundaryConfig::open_all(),
        _ => BoundaryConfig::closed(),
    }
}

fn scenario_params(scenario: Scenario, sim: &SimConfig) -> (f32, f32, f32) {
    match scenario {
        Scenario::IncompressibleFsiRotor => (0.40, 1.60, 0.05),
        Scenario::CompressibleBlast
        | Scenario::CompressibleNozzle
        | Scenario::CompressibleNozzleSmoke
        | Scenario::CompressibleScramjet
        | Scenario::CompressibleRde
        | Scenario::CompressibleSponge => (0.0, 0.0, 0.0),
        _ => (sim.vorticity, sim.buoyancy, sim.temp_relax),
    }
}

struct ScenarioRuntime {
    shapes: Vec<ShapeGpu>,
    emitters: Vec<EmitterGpu>,
    sim_time: f32,
    fsi: bool,
}

impl ScenarioRuntime {
    fn new(scenario: Scenario) -> Self {
        let (preset, fsi) = match scenario {
            Scenario::IncompressibleFsiRotor => (Some(PresetId::AutorotatingRotor), true),
            Scenario::CompressibleScramjet => (Some(PresetId::ScramjetCombustor), false),
            Scenario::CompressibleRde => (Some(PresetId::RotatingDetonation), false),
            _ => (None, false),
        };
        let (shapes, emitters) = preset
            .map(|id| {
                let scene = id.build();
                (scene.shapes, scene.emitters)
            })
            .unwrap_or_default();
        Self {
            shapes,
            emitters,
            sim_time: 0.0,
            fsi,
        }
    }

    fn force_readout(&self, fluid: &GpuFluid) -> Option<SolidForceGpu> {
        let idx = self.shapes.iter().position(|shape| shape.is_dynamic())?;
        fluid.cached_solid_force(idx)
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
    runtime: &mut ScenarioRuntime,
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
            fluid.write_solid_uniform(queue, 0.08, &shapes, None);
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
            fluid.write_solid_uniform(queue, 0.04, &shapes, None);
            fluid.write_emitter_uniform(queue, FIXED_DT, &emitters);
            fluid.write_step_uniforms(queue, FIXED_DT, vort_eps, buoyancy, temp_relax, idle);
            false
        }
        Scenario::CompressibleBlast => {
            fluid.write_solid_uniform(queue, 0.02, &[], None);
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
            fluid.write_solid_uniform(queue, 0.02, &shapes, None);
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
            fluid.write_solid_uniform(queue, 0.02, &shapes, None);
            fluid.write_emitter_uniform(queue, FIXED_DT, &[smoke]);
            fluid.write_step_uniforms(queue, FIXED_DT, vort_eps, buoyancy, temp_relax, idle);
            false
        }
        Scenario::IncompressibleFsiRotor
        | Scenario::CompressibleScramjet
        | Scenario::CompressibleRde => {
            let step_dt = fluid.step_dt();
            fluid.write_solid_uniform(queue, 0.02, &runtime.shapes, None);
            fluid.write_emitter_uniform_at(queue, step_dt, runtime.sim_time, &runtime.emitters);
            fluid.write_step_uniforms(queue, FIXED_DT, vort_eps, buoyancy, temp_relax, idle);
            false
        }
        Scenario::CompressibleSponge => {
            fluid.write_solid_uniform(queue, 0.02, &[], None);
            let src = if frame == 0 {
                SourceUniform {
                    pos_uv: [0.68, 0.50],
                    prev_uv: [0.68, 0.50],
                    radius_uv: 0.055,
                    strength: 2.4,
                    mode: 4,
                    dt: FIXED_DT,
                    ..Default::default()
                }
            } else {
                idle
            };
            fluid.write_step_uniforms(queue, FIXED_DT, vort_eps, buoyancy, temp_relax, src);
            frame == 0
        }
        Scenario::Paused => {
            fluid.write_solid_uniform(queue, 0.08, &[], None);
            fluid.write_step_uniforms(queue, FIXED_DT, vort_eps, buoyancy, temp_relax, idle);
            false
        }
    }
}

fn panel_flags(sim: &SimConfig, tool: &ToolState, tracer_f16: bool) -> u32 {
    CanvasInputState::default().panel_flags(
        tool,
        sim.tone_map,
        sim.solver_mode,
        sim.canvas_style.is_light(),
    ) | (u32::from(sim.approx_hdr_half_res) << 9)
        | (u32::from(tracer_f16) << 10)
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
    let paused = case.scenario == Scenario::Paused;
    let sim = SimConfig {
        vel_grid: case.vel_n,
        tracer_grid: case.tracer_n,
        solver_mode: case.solver_mode,
        pressure_solver: case.pressure_solver,
        bloom: case.bloom,
        tone_map: case.render.tone_map,
        canvas_style: case.render.canvas_style,
        lic_strength: case.render.lic_strength,
        piv_enabled: case.render.piv_enabled,
        piv_count_k: case.render.piv_count_k,
        piv_trail: case.render.piv_trail,
        piv_inertia: case.render.piv_inertia,
        piv_style: case.render.piv_style,
        gi_enabled: case.render.gi_enabled,
        gi_chamber_light: case.render.gi_chamber_light,
        gi_shadow_depth: case.render.gi_shadow_depth,
        gi_fire_gain: case.render.gi_fire_gain,
        approx_hdr_half_res: case.render.approx_hdr_half_res,
        paused,
        ..Default::default()
    };
    let tool = ToolState::default();
    let bench_scene = SceneObjects::default();
    let bench_projects = ProjectStore::default();
    let base_flags = panel_flags(&sim, &tool, case.tracer_f16);
    let optics_mode = sim.canvas_style.gpu_id() | (u32::from(sim.lic_all_views) << 8);

    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(SURFACE_W as f32, SURFACE_H as f32),
        )),
        ..Default::default()
    };

    let mut frames = Vec::with_capacity(rounds * sample_frames);
    let mut round_total_medians = Vec::with_capacity(rounds);
    let mut round_pressure_medians = Vec::with_capacity(rounds);
    let mut round_wall_ms_per_frame = Vec::with_capacity(rounds);
    let mut metrics = SnapshotMetrics::default();
    let mut stats = SimStats::default();
    let mut final_uv = None;
    let mut force_readout = None;

    for round in 0..rounds {
        if round > 0 {
            let mut enc = device.create_command_encoder(&Default::default());
            fluid.reset(&mut enc);
            queue.submit(std::iter::once(enc.finish()));
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            renderer.reset_particles();
            fluid.boundary = scenario_boundary(case.scenario);
            fluid.write_boundary_uniform(queue, None, None);
        }
        let mut runtime = ScenarioRuntime::new(case.scenario);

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
                    runtime.sim_time,
                );
            });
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
                base_flags,
                runtime.sim_time,
                sim.lic_strength.clamp(0.0, 1.0),
                optics_mode,
            );
            let main_rect = panel_uniforms[0].rect_px;
            let frame_step_dt = fluid.step_dt();
            let sim_frame_dt = if paused {
                0.0
            } else {
                frame_step_dt * case.substeps as f32
            };
            let wall_frame_dt = if paused {
                0.0
            } else {
                FIXED_DT * case.substeps as f32
            };
            let gi_active = sim.gi_enabled && views.main == ViewKind::Tracer;
            let bloom_active = sim.bloom > 0.001
                && views.main == ViewKind::Tracer
                && sim.canvas_style.supports_bloom();
            let render_activity = RenderPassActivity {
                bloom: bloom_active,
                gi: gi_active,
                piv_advect: sim.piv_enabled,
                piv_trail: sim.piv_enabled && !paused,
            };
            let gi_cfg = GiFrameConfig {
                enabled: gi_active,
                chamber_light: sim.gi_chamber_light,
                shadow_depth: sim.gi_shadow_depth,
                fire_gi: sim.gi_fire_gain,
                vel_n: dims.vel_n,
                tracer_n: dims.tracer_n,
                is_compressible: sim.solver_mode == SolverMode::Compressible,
                is_light: sim.canvas_style.is_light(),
                use_f16: case.tracer_f16,
            };
            let piv_cfg = PivFrameConfig {
                enabled: sim.piv_enabled,
                count_k: sim.piv_count_k,
                style: sim.piv_style,
                trail: sim.piv_trail,
                inertia: sim.piv_inertia,
                dt: sim_frame_dt,
                age_dt: wall_frame_dt,
                max_speed: cached_stats.max_velocity,
                time_sec: runtime.sim_time,
                vel_n: dims.vel_n,
                paused,
                is_light: sim.canvas_style.is_light(),
                reset: false,
                rect_px: main_rect,
                corner_radius_px: panel_uniforms[0].corner_radius_px,
            };

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-frame-encoder"),
            });
            let source_active =
                apply_scenario(&mut fluid, queue, case.scenario, frame, &sim, &mut runtime);
            if paused {
                let ts = sampling.then(|| profiler.step_writer(0));
                fluid.encode_reduce_profiled(&mut encoder, ts);
            } else {
                let (vort_eps, buoyancy, _) = scenario_params(case.scenario, &sim);
                for s in 0..case.substeps {
                    let ts = sampling.then(|| profiler.step_writer(s));
                    fluid.encode_step_profiled(&mut encoder, vort_eps, buoyancy, source_active, ts);
                }
            }
            fluid.schedule_stats_copy(&mut encoder);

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
                sim.piv_enabled.then_some(piv_cfg),
                Some(gi_cfg),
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

            fluid.begin_stats_map();
            if sampling {
                let (_, has_buoyancy, _) = scenario_params(case.scenario, &sim);
                let sources_active = fluid.sources_pass_active(source_active);
                let t = profiler.read_frame_sync(
                    device,
                    case.substeps,
                    case.solver_mode,
                    sources_active,
                    has_buoyancy > 0.0,
                    render_activity,
                    paused,
                );
                fluid.poll_stats(device);
                round_frames.push(t);
                frames.push(t);
            } else {
                let _ = device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                });
                fluid.poll_stats(device);
            }
            if runtime.fsi && sim_frame_dt > 1e-6 {
                let forces = fluid.take_solid_forces();
                step_rigid_bodies(&mut runtime.shapes, forces, sim_frame_dt, None);
            }
            runtime.sim_time += sim_frame_dt;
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
            force_readout = runtime.force_readout(&fluid);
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
        force_readout,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panel_flags_carry_supersonic_tone_and_approx_bits() {
        let tool = ToolState::default();
        let mut sim = SimConfig {
            solver_mode: SolverMode::Compressible,
            tone_map: ToneMapKind::Filmic,
            approx_hdr_half_res: true,
            ..Default::default()
        };
        let flags = panel_flags(&sim, &tool, true);
        assert_ne!(flags & (1 << 7), 0, "compressible display branch bit");
        assert_eq!((flags >> 3) & 3, 1, "filmic tone bits");
        assert_ne!(flags & (1 << 9), 0, "half-res HDR bit");
        assert_ne!(flags & (1 << 10), 0, "f16 tracer bit");

        sim.solver_mode = SolverMode::Incompressible;
        sim.tone_map = ToneMapKind::Agx;
        sim.approx_hdr_half_res = false;
        let flags = panel_flags(&sim, &tool, false);
        assert_eq!(flags & (1 << 7), 0);
        assert_eq!((flags >> 3) & 3, 0);
        assert_eq!(flags & (1 << 9), 0);
        assert_eq!(flags & (1 << 10), 0);
    }
}
