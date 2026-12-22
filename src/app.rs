use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::config::{
    DEFAULT_WINDOW_HEIGHT, DEFAULT_WINDOW_WIDTH, FIXED_DT, MAX_SUBSTEPS, MIN_WINDOW_HEIGHT,
    MIN_WINDOW_WIDTH, SimConfig, ToneMapKind, ViewLayoutState,
};
use crate::fluid::GpuFluid;
use crate::fluid::fields::GridDims;
use crate::gpu::GpuContext;
use crate::layout::WorkspaceLayout;
use crate::render::Renderer;
use crate::render::panels::build_panel_uniforms;
use crate::tool::{CanvasInputState, ToolKind, ToolState};
use crate::ui::{self, UiAction};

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
    sim_time_sec: f32,
}

pub struct App {
    runtime: Option<RuntimeState>,
    sim: SimConfig,
    views: ViewLayoutState,
    tool: ToolState,
    canvas_input: CanvasInputState,
    prev_sim_uv: Option<[f32; 2]>,
    pending_clear_tracer: bool,
    pending_reset_scene: bool,
    tune_open: bool,
    pointer_over_ui: bool,
}

impl App {
    pub fn new() -> Self {
        Self {
            runtime: None,
            sim: SimConfig::default(),
            views: ViewLayoutState::default(),
            tool: ToolState::default(),
            canvas_input: CanvasInputState::default(),
            prev_sim_uv: None,
            pending_clear_tracer: false,
            pending_reset_scene: false,
            tune_open: false,
            pointer_over_ui: false,
        }
    }

    fn apply_action(&mut self, action: UiAction) {
        match action {
            UiAction::SwapDiagSlot(slot) => self.views.swap_with_main(slot),
            UiAction::RestoreTracer => self.views.restore_tracer(),
            UiAction::ClearTracer => self.pending_clear_tracer = true,
            UiAction::TogglePause => self.sim.paused = !self.sim.paused,
            UiAction::SetSpeed(speed) => self.sim.sim_speed = speed,
            UiAction::ToggleTuneDrawer => self.tune_open = !self.tune_open,
            UiAction::CloseTuneDrawer => self.tune_open = false,
            UiAction::ToggleContextCard => {
                self.tool.context_minimized = !self.tool.context_minimized;
            }
            UiAction::SelectTool(kind) => {
                self.tool.active = kind;
                self.canvas_input.cancel_interaction();
                self.prev_sim_uv = None;
            }
        }
    }

    fn handle_key(&mut self, code: KeyCode) {
        match code {
            KeyCode::Space => self.sim.paused = !self.sim.paused,
            KeyCode::Digit1 => self.apply_action(UiAction::SelectTool(ToolKind::Tracer)),
            KeyCode::Digit2 => self.apply_action(UiAction::SelectTool(ToolKind::Stir)),
            KeyCode::Digit3 => self.apply_action(UiAction::SelectTool(ToolKind::Temperature)),
            KeyCode::Digit4 => self.apply_action(UiAction::SelectTool(ToolKind::Solid)),
            KeyCode::Digit0 => self.views.restore_tracer(),
            KeyCode::KeyC => self.pending_clear_tracer = true,
            KeyCode::KeyM => self.tool.context_minimized = !self.tool.context_minimized,
            KeyCode::KeyT => self.tune_open = !self.tune_open,
            KeyCode::KeyR => {
                self.pending_reset_scene = true;
                self.canvas_input.cancel_interaction();
                self.prev_sim_uv = None;
            }
            KeyCode::Escape => {
                if self.tune_open {
                    self.tune_open = false;
                } else {
                    self.canvas_input.cancel_interaction();
                    self.prev_sim_uv = None;
                }
            }
            _ => {}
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
            rt.renderer.rebind_fields(&rt.gpu.device, &rt.fluid.buffers);
        }

        let now = Instant::now();
        let dt = now
            .duration_since(rt.last_frame)
            .as_secs_f32()
            .clamp(1e-4, 0.25);
        rt.last_frame = now;
        let inst_fps = 1.0 / dt;
        rt.fps_ema = rt.fps_ema * 0.9 + inst_fps * 0.1;

        let mut substeps = 0u32;
        if !self.sim.paused {
            rt.sim_accumulator =
                (rt.sim_accumulator + dt * self.sim.sim_speed).min(FIXED_DT * MAX_SUBSTEPS as f32);
            while rt.sim_accumulator >= FIXED_DT && substeps < MAX_SUBSTEPS {
                rt.sim_accumulator -= FIXED_DT;
                rt.sim_time_sec += FIXED_DT;
                substeps += 1;
            }
        }

        let size = rt.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        let ppp = rt.window.scale_factor() as f32;
        rt.layout = WorkspaceLayout::compute(size.width as f32 / ppp, size.height as f32 / ppp);

        if let Some(pt) = self.canvas_input.pointer_pt {
            self.canvas_input.pointer_uv = if self.pointer_over_ui {
                None
            } else {
                rt.layout.map_pointer_to_sim(pt)
            };
        }

        let stats = rt.fluid.cached_stats();
        let raw_input = rt.egui_state.take_egui_input(&rt.window);
        let mut ui_out = None;
        let full_output = rt.egui_ctx.run_ui(raw_input, |ui| {
            ui_out = Some(ui::build_ui(
                ui.ctx(),
                &rt.layout,
                &mut self.sim,
                &self.views,
                &mut self.tool,
                stats,
                self.tune_open,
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
        let sim_side_pt = rt.layout.sim_viewport.w;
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

        let Some(rt) = self.runtime.as_mut() else {
            return;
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

        if self.pending_reset_scene {
            rt.fluid.reset(&mut encoder);
            rt.fluid.schedule_stats_copy(&mut encoder);
            self.pending_reset_scene = false;
            self.pending_clear_tracer = false;
        } else if self.pending_clear_tracer {
            rt.fluid.clear_tracer(&mut encoder);
            rt.fluid.encode_reduce(&mut encoder);
            rt.fluid.schedule_stats_copy(&mut encoder);
            self.pending_clear_tracer = false;
        }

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

        let surface_w = rt.gpu.surface_config.width;
        let surface_h = rt.gpu.surface_config.height;
        let pointer_uv = self.canvas_input.pointer_uv.unwrap_or([-1.0, -1.0]);
        let brush_radius_uv =
            (self.tool.active_brush_radius_px() / sim_side_pt.max(1.0)).clamp(0.01, 0.25);
        let tone_bits = match self.sim.tone_map {
            ToneMapKind::Agx => 0u32,
            ToneMapKind::Filmic => 1u32,
            ToneMapKind::Linear => 2u32,
        };
        let base_flags = (u32::from(self.canvas_input.lmb_down))
            | (u32::from(self.canvas_input.rmb_down) << 1)
            | (tone_bits << 3);
        let panel_uniforms = build_panel_uniforms(
            &rt.layout,
            &self.views,
            [dims.vel_n, dims.tracer_n],
            ppp,
            pointer_uv,
            brush_radius_uv,
            (self.sim.refraction_pct / 100.0).clamp(0.0, 1.0),
            self.tool.accent_rgb_f32(self.canvas_input.rmb_down),
            base_flags,
        );

        let (extra_cmds, freed_textures) = rt.renderer.encode_frame(
            &rt.gpu.device,
            &rt.gpu.queue,
            &mut encoder,
            &view,
            surface_w,
            surface_h,
            ppp,
            &panel_uniforms,
            rt.fluid.vel_swap_index(),
            rt.fluid.tracer_swap_index(),
            &rt.egui_ctx,
            full_output,
        );

        rt.gpu.queue.submit(
            extra_cmds
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        rt.fluid.begin_stats_map();
        rt.renderer.free_textures(&freed_textures);
        rt.gpu.queue.present(frame);

        for action in pending_actions {
            self.apply_action(action);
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

        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("failed to create main window"),
        );

        let gpu = GpuContext::new(window.clone());
        let dims = GridDims::new(self.sim.vel_grid, self.sim.tracer_grid);
        let fluid = GpuFluid::new(&gpu.device, dims);
        let renderer = Renderer::new(&gpu.device, gpu.surface_config.format, &fluid.buffers);

        let egui_ctx = egui::Context::default();
        ui::theme::apply_theme(&egui_ctx);
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );

        let size = window.inner_size();
        let ppp = window.scale_factor() as f32;
        let layout = WorkspaceLayout::compute(size.width as f32 / ppp, size.height as f32 / ppp);

        println!(
            "[GasLab] Startup: {} ({:?}) | VEL {} | TRACER {} | Solver: {:?} ({} iters) | FIXED_DT: {:.5}s | MAX_SUBSTEPS: {}",
            gpu.adapter_info.name,
            gpu.adapter_info.backend,
            self.sim.vel_grid,
            self.sim.tracer_grid,
            self.sim.pressure_solver,
            fluid.rbgs_iters,
            FIXED_DT,
            MAX_SUBSTEPS,
        );

        let now = Instant::now();
        self.runtime = Some(RuntimeState {
            window,
            gpu,
            fluid,
            renderer,
            egui_ctx,
            egui_state,
            layout,
            last_frame: now,
            fps_ema: 60.0,
            sim_accumulator: 0.0,
            sim_time_sec: 0.0,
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
            WindowEvent::Resized(new_size) => {
                rt.gpu.resize(new_size.width, new_size.height);
                rt.window.request_redraw();
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                let sz = rt.window.inner_size();
                rt.gpu.resize(sz.width, sz.height);
                rt.window.request_redraw();
            }
            WindowEvent::CursorMoved { position, .. } => {
                let ppp = rt.window.scale_factor() as f32;
                let pt = [position.x as f32 / ppp, position.y as f32 / ppp];
                self.canvas_input.pointer_pt = Some(pt);
                self.canvas_input.pointer_uv = if egui_resp.consumed || self.pointer_over_ui {
                    None
                } else {
                    rt.layout.map_pointer_to_sim(pt)
                };
            }
            WindowEvent::CursorLeft { .. } => {
                self.canvas_input.pointer_pt = None;
                self.canvas_input.pointer_uv = None;
                self.prev_sim_uv = None;
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                if pressed && (egui_resp.consumed || self.pointer_over_ui) {
                    return;
                }
                if pressed && self.canvas_input.pointer_uv.is_none() {
                    return;
                }
                match button {
                    MouseButton::Left => {
                        if pressed && !self.canvas_input.lmb_down {
                            self.canvas_input.lmb_just_pressed = true;
                        }
                        self.canvas_input.lmb_down = pressed;
                        if pressed {
                            self.prev_sim_uv = self.canvas_input.pointer_uv;
                            self.canvas_input.drag_origin_uv = self.canvas_input.pointer_uv;
                        } else {
                            self.canvas_input.drag_origin_uv = None;
                        }
                    }
                    MouseButton::Right => {
                        self.canvas_input.rmb_down = pressed;
                        if pressed {
                            self.prev_sim_uv = self.canvas_input.pointer_uv;
                        }
                    }
                    _ => {}
                }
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
                    self.tool.adjust_brush_radius(lines);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed
                    && !event.repeat
                    && !egui_resp.consumed
                    && !rt.egui_ctx.egui_wants_keyboard_input()
                    && let PhysicalKey::Code(code) = event.physical_key
                {
                    self.handle_key(code);
                }
            }
            WindowEvent::RedrawRequested => {
                self.render();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(rt) = &self.runtime {
            rt.window.request_redraw();
        }
    }
}
