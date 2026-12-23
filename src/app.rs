use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::PhysicalKey;
use winit::window::{Window, WindowId};

use crate::config::{
    DEFAULT_WINDOW_HEIGHT, DEFAULT_WINDOW_WIDTH, FIXED_DT, MAX_SUBSTEPS, MIN_WINDOW_HEIGHT,
    MIN_WINDOW_WIDTH, SimConfig, ViewLayoutState,
};
use crate::fluid::GpuFluid;
use crate::fluid::fields::GridDims;
use crate::gpu::GpuContext;
use crate::input::{ActionCtx, apply_ui_action, handle_key_code};
use crate::layout::WorkspaceLayout;
use crate::presets::PresetId;
use crate::render::Renderer;
use crate::render::panels::build_panel_uniforms;
use crate::scene::SceneObjects;
use crate::tool::{CanvasInputState, PendingClears, ToolState};
use crate::ui;
use crate::ui::state::{RightTab, UiState};
use crate::ui::theme::Palette;

struct RuntimeState {
    window: Arc<Window>,
    gpu: GpuContext,
    fluid: GpuFluid,
    renderer: Renderer,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    layout: WorkspaceLayout,
    last_frame: Instant,
    fps_ema: f32,
    sim_accumulator: f32,
}

#[derive(Default)]
pub struct App {
    runtime: Option<RuntimeState>,
    sim: SimConfig,
    views: ViewLayoutState,
    tool: ToolState,
    scene: SceneObjects,
    ui: UiState,
    canvas_input: CanvasInputState,
    prev_sim_uv: Option<[f32; 2]>,
    pending: PendingClears,
    pending_preset: Option<PresetId>,
    active_preset: Option<PresetId>,
    pointer_over_ui: bool,
}

impl App {
    pub fn new() -> Self {
        Self::default()
    }

    fn action_ctx(&mut self) -> ActionCtx<'_> {
        ActionCtx {
            sim: &mut self.sim,
            views: &mut self.views,
            tool: &mut self.tool,
            scene: &mut self.scene,
            ui: &mut self.ui,
            canvas_input: &mut self.canvas_input,
            prev_sim_uv: &mut self.prev_sim_uv,
            pending: &mut self.pending,
            pending_preset: &mut self.pending_preset,
            active_preset: &mut self.active_preset,
        }
    }

    fn render(&mut self) {
        let Some(rt) = self.runtime.as_mut() else {
            return;
        };

        rt.fluid.poll_stats(&rt.gpu.device);

        // Rebuild GPU fluid buffers cleanly if user changed resolution preset in Tune
        let target_dims = GridDims::new(self.sim.vel_grid, self.sim.tracer_grid);
        if rt.fluid.dims() != target_dims {
            println!(
                "[GasLab] Rebuilding fluid grid: VEL {} | TRACER {}",
                target_dims.vel_n, target_dims.tracer_n
            );
            rt.fluid = GpuFluid::new(&rt.gpu.device, target_dims);
            rt.fluid.solver_mode = self.sim.solver_mode;
            rt.fluid.pressure_solver = self.sim.pressure_solver;
            rt.fluid.boundary = self.scene.boundary.clone();
            rt.renderer.rebind_fields(
                &rt.gpu.device,
                &rt.fluid.buffers,
                &rt.fluid.solid_uniform_buf,
                &rt.fluid.boundary_uniform_buf,
            );
        }
        let mode_changed = rt.fluid.solver_mode != self.sim.solver_mode;
        rt.fluid.solver_mode = self.sim.solver_mode;
        rt.fluid.pressure_solver = self.sim.pressure_solver;
        rt.fluid.boundary = self.scene.boundary.clone();

        let now = Instant::now();
        let dt = now
            .duration_since(rt.last_frame)
            .as_secs_f32()
            .clamp(1e-4, 0.25);
        rt.last_frame = now;
        rt.fps_ema = rt.fps_ema * 0.9 + (1.0 / dt) * 0.1;

        let mut substeps = 0u32;
        if !self.sim.paused {
            rt.sim_accumulator = (rt.sim_accumulator + dt).min(FIXED_DT * MAX_SUBSTEPS as f32);
            while rt.sim_accumulator >= FIXED_DT && substeps < MAX_SUBSTEPS {
                rt.sim_accumulator -= FIXED_DT;
                substeps += 1;
            }
        }

        let size = rt.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        let ppp = rt.window.scale_factor() as f32;
        rt.layout = WorkspaceLayout::compute_with_panes(
            size.width as f32 / ppp,
            size.height as f32 / ppp,
            self.ui.left_open,
            self.ui.right_open,
            self.ui.right_tab == RightTab::Lenses,
        );

        if let Some(pt) = self.canvas_input.pointer_pt {
            self.canvas_input.pointer_uv = if self.pointer_over_ui {
                None
            } else {
                rt.layout.map_pointer_to_sim(pt)
            };
        }

        let stats = rt.fluid.cached_stats();
        let sim_side_pt = rt.layout.sim_viewport.w;
        let emitter_preview = self
            .canvas_input
            .active_emitter_preview(&self.tool, sim_side_pt);
        let hovered_emitter = self
            .canvas_input
            .hovered_emitter(&self.tool, &self.scene.emitters);
        let raw_input = rt.egui_state.take_egui_input(&rt.window);
        let mut ui_out = None;
        let full_output = rt.egui_ctx.run_ui(raw_input, |ui| {
            ui_out = Some(ui::build_ui(
                ui.ctx(),
                &rt.layout,
                &mut self.sim,
                &self.views,
                &mut self.tool,
                &mut self.scene,
                &self.ui,
                emitter_preview,
                hovered_emitter,
                stats,
                self.active_preset,
                rt.fps_ema,
            ));
        });

        rt.egui_state
            .handle_platform_output(&rt.window, full_output.platform_output.clone());

        let mut pending_actions = Vec::new();
        if let Some(out) = ui_out {
            self.pointer_over_ui = out.pointer_over_ui;
            pending_actions = out.actions;
            if self.pointer_over_ui {
                self.canvas_input.pointer_uv = None;
                self.prev_sim_uv = None;
            }
        }

        let dims = rt.fluid.dims();
        let source_step = if substeps > 0 {
            Some(self.canvas_input.build_source_uniform(
                &self.tool,
                &mut self.prev_sim_uv,
                dims,
                sim_side_pt,
                substeps,
            ))
        } else {
            None
        };

        let frame = match rt.gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                rt.gpu.reconfigure();
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return,
            wgpu::CurrentSurfaceTexture::Validation => {
                panic!("wgpu surface validation error while acquiring texture");
            }
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = rt
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gaslab-frame-encoder"),
            });

        if let Some(preset) = self.pending_preset.take() {
            preset
                .build()
                .apply(&mut self.sim, &mut rt.fluid, &mut self.scene, &mut encoder);
            self.pending = PendingClears::default();
        } else {
            if mode_changed {
                rt.fluid.clear_flow(&mut encoder);
                rt.fluid.clear_temperature(&mut encoder);
            }
            if self.pending.reset_all {
                self.active_preset = None;
            }
            self.pending
                .apply(&mut rt.fluid, &mut self.scene, &mut encoder);
        }
        rt.fluid.boundary = self.scene.boundary.clone();
        self.scene.sync_solid_flags();
        self.canvas_input
            .update_solid_drag_velocities(&mut self.scene, substeps);

        let preview = self.canvas_input.active_solid_preview(&self.tool);
        rt.fluid.write_solid_uniform(
            &rt.gpu.queue,
            FIXED_DT,
            self.tool.solid_soft_landing_ms * 0.001,
            &self.scene.shapes,
            preview,
        );
        rt.fluid
            .write_emitter_uniform(&rt.gpu.queue, FIXED_DT, &self.scene.emitters);
        let bc_hover = self.canvas_input.active_boundary_hover(&self.tool);
        let bc_sel = self.scene.selected_boundary_idx();
        rt.fluid
            .write_boundary_uniform(&rt.gpu.queue, bc_hover, bc_sel);

        if let Some((src_uniform, has_source)) = source_step {
            rt.fluid.write_step_uniforms(
                &rt.gpu.queue,
                FIXED_DT,
                self.sim.vorticity,
                self.sim.buoyancy,
                self.sim.temp_relax,
                src_uniform,
            );
            for _ in 0..substeps {
                rt.fluid.encode_step(
                    &mut encoder,
                    self.sim.vorticity,
                    self.sim.buoyancy,
                    has_source,
                );
            }
            rt.fluid.schedule_stats_copy(&mut encoder);
        }

        let panel_uniforms = build_panel_uniforms(
            &rt.layout,
            &self.views,
            [dims.vel_n, dims.tracer_n],
            ppp,
            self.canvas_input.pointer_uv.unwrap_or([-1.0, -1.0]),
            (self.tool.active_brush_radius_px() / sim_side_pt.max(1.0)).clamp(0.01, 0.25),
            (self.sim.refraction_pct / 100.0).clamp(0.0, 1.0),
            self.sim.bloom.clamp(0.0, 1.0),
            self.tool.accent_rgb_f32(self.canvas_input.rmb_down),
            self.canvas_input.panel_flags(
                &self.tool,
                self.sim.tone_map,
                self.sim.solver_mode,
                self.ui.chamber_mode.is_light(),
            ),
        );
        let clear_color = Palette::for_theme(self.ui.theme).clear_color_wgpu();
        let (extra_cmds, freed_textures) = rt.renderer.encode_frame(
            &rt.gpu.device,
            &rt.gpu.queue,
            &mut encoder,
            &view,
            rt.gpu.surface_config.width,
            rt.gpu.surface_config.height,
            ppp,
            &panel_uniforms,
            rt.fluid.vel_swap_index(),
            rt.fluid.tracer_swap_index(),
            &rt.egui_ctx,
            full_output,
            clear_color,
        );

        rt.gpu.queue.submit(
            extra_cmds
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        rt.fluid.begin_stats_map();
        rt.renderer.free_textures(&freed_textures);
        rt.gpu.queue.present(frame);

        let mut theme_changed = false;
        let egui_ctx = rt.egui_ctx.clone();
        for action in pending_actions {
            theme_changed |= apply_ui_action(action, &mut self.action_ctx());
        }
        if theme_changed {
            ui::theme::apply_theme(&egui_ctx, self.ui.theme);
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.runtime.is_some() {
            return;
        }

        let attrs = Window::default_attributes()
            .with_title("GasLab")
            .with_inner_size(LogicalSize::new(
                DEFAULT_WINDOW_WIDTH,
                DEFAULT_WINDOW_HEIGHT,
            ))
            .with_min_inner_size(LogicalSize::new(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT));
        let window = Arc::new(event_loop.create_window(attrs).expect("create main window"));
        let gpu = GpuContext::new(window.clone());
        let dims = GridDims::new(self.sim.vel_grid, self.sim.tracer_grid);
        let fluid = GpuFluid::new(&gpu.device, dims);
        let renderer = Renderer::new(
            &gpu.device,
            gpu.surface_config.format,
            &fluid.buffers,
            &fluid.solid_uniform_buf,
            &fluid.boundary_uniform_buf,
        );

        let egui_ctx = egui::Context::default();
        ui::theme::configure_fonts(&egui_ctx);
        ui::theme::apply_theme(&egui_ctx, self.ui.theme);
        let ppp = window.scale_factor() as f32;
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(ppp),
            None,
            None,
        );

        let size = window.inner_size();
        let layout = WorkspaceLayout::compute(size.width as f32 / ppp, size.height as f32 / ppp);
        println!(
            "[GasLab] Startup: {} ({:?}) | VEL {} | TRACER {} | {:?} (MG {}x{}, RBGS {})",
            gpu.adapter_info.name,
            gpu.adapter_info.backend,
            self.sim.vel_grid,
            self.sim.tracer_grid,
            self.sim.pressure_solver,
            fluid.mg_level_count(),
            fluid.mg_vcycles(),
            fluid.rbgs_iters,
        );

        self.runtime = Some(RuntimeState {
            window,
            gpu,
            fluid,
            renderer,
            egui_ctx,
            egui_state,
            layout,
            last_frame: Instant::now(),
            fps_ema: 60.0,
            sim_accumulator: 0.0,
        });
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(rt) = self.runtime.as_mut() else {
            return;
        };

        let egui_resp = rt.egui_state.on_window_event(&rt.window, &event);
        if egui_resp.repaint {
            rt.window.request_redraw();
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(s) => {
                rt.gpu.resize(s.width, s.height);
                rt.window.request_redraw();
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                let s = rt.window.inner_size();
                rt.gpu.resize(s.width, s.height);
                rt.window.request_redraw();
            }
            WindowEvent::CursorMoved { position, .. } => {
                let ppp = rt.window.scale_factor() as f32;
                let pt = [position.x as f32 / ppp, position.y as f32 / ppp];
                self.canvas_input.pointer_pt = Some(pt);
                self.canvas_input.pointer_uv = (!egui_resp.consumed && !self.pointer_over_ui)
                    .then(|| rt.layout.map_pointer_to_sim(pt))
                    .flatten();
                self.canvas_input
                    .handle_cursor_moved(&self.tool, &mut self.scene);
            }
            WindowEvent::CursorLeft { .. } => {
                self.canvas_input.pointer_pt = None;
                self.canvas_input.pointer_uv = None;
                self.prev_sim_uv = None;
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                let over_ui = egui_resp.consumed || self.pointer_over_ui;
                if pressed && !over_ui && self.ui.any_popover_open() {
                    self.ui.close_popovers();
                    return;
                }
                if pressed && (over_ui || self.canvas_input.pointer_uv.is_none()) {
                    return;
                }
                self.canvas_input.handle_mouse_button(
                    &mut self.tool,
                    &mut self.scene,
                    &mut self.prev_sim_uv,
                    rt.layout.sim_viewport.w,
                    button,
                    pressed,
                );
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if egui_resp.consumed || self.pointer_over_ui {
                    return;
                }
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) / 32.0,
                };
                if lines.abs() > 0.0 {
                    self.canvas_input.handle_mouse_wheel(
                        &mut self.tool,
                        &mut self.scene,
                        lines,
                        rt.layout.sim_viewport.w,
                    );
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed
                    && !event.repeat
                    && !egui_resp.consumed
                    && !rt.egui_ctx.egui_wants_keyboard_input()
                    && let PhysicalKey::Code(code) = event.physical_key
                {
                    handle_key_code(code, &mut self.action_ctx());
                }
            }
            WindowEvent::RedrawRequested => self.render(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(rt) = &self.runtime {
            rt.window.request_redraw();
        }
    }
}
