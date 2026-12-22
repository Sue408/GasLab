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
    MIN_WINDOW_WIDTH, SimConfig, ViewLayoutState,
};
use crate::gpu::GpuContext;
use crate::layout::WorkspaceLayout;
use crate::render::Renderer;
use crate::render::panels::PanelUniform;
use crate::tool::{CanvasInputState, ToolKind, ToolState};
use crate::ui::{self, UiAction};

struct RuntimeState {
    window: Arc<Window>,
    gpu: GpuContext,
    renderer: Renderer,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    layout: WorkspaceLayout,
    start_time: Instant,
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
            tune_open: false,
            pointer_over_ui: false,
        }
    }

    fn apply_action(&mut self, action: UiAction) {
        match action {
            UiAction::SwapDiagSlot(slot) => self.views.swap_with_main(slot),
            UiAction::RestoreTracer => self.views.restore_tracer(),
            UiAction::ClearTracer => {
                // M0 placeholder: tracer buffer clears in M1.
            }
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
            KeyCode::KeyC => self.apply_action(UiAction::ClearTracer),
            KeyCode::KeyM => self.tool.context_minimized = !self.tool.context_minimized,
            KeyCode::KeyT => self.tune_open = !self.tune_open,
            KeyCode::KeyR => {
                self.sim = SimConfig::default();
                self.views = ViewLayoutState::default();
                self.canvas_input.cancel_interaction();
            }
            KeyCode::Escape => {
                if self.tune_open {
                    self.tune_open = false;
                } else {
                    self.canvas_input.cancel_interaction();
                }
            }
            _ => {}
        }
    }

    fn render(&mut self) {
        let Some(rt) = self.runtime.as_mut() else {
            return;
        };

        let now = Instant::now();
        let dt = now
            .duration_since(rt.last_frame)
            .as_secs_f32()
            .clamp(1e-4, 0.25);
        rt.last_frame = now;
        let inst_fps = 1.0 / dt;
        rt.fps_ema = rt.fps_ema * 0.9 + inst_fps * 0.1;
        if !self.sim.paused {
            rt.sim_accumulator =
                (rt.sim_accumulator + dt * self.sim.sim_speed).min(FIXED_DT * MAX_SUBSTEPS as f32);
            let mut steps = 0;
            while rt.sim_accumulator >= FIXED_DT && steps < MAX_SUBSTEPS {
                rt.sim_accumulator -= FIXED_DT;
                rt.sim_time_sec += FIXED_DT;
                steps += 1;
            }
        }

        let size = rt.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        let ppp = rt.window.scale_factor() as f32;
        rt.layout = WorkspaceLayout::compute(size.width as f32 / ppp, size.height as f32 / ppp);

        // Keep normalized pointer in sync if window resized
        if let Some(pt) = self.canvas_input.pointer_pt {
            self.canvas_input.pointer_uv = if self.pointer_over_ui {
                None
            } else {
                rt.layout.map_pointer_to_sim(pt)
            };
        }

        let raw_input = rt.egui_state.take_egui_input(&rt.window);
        let mut ui_out = None;
        let full_output = rt.egui_ctx.run_ui(raw_input, |ui| {
            ui_out = Some(ui::build_ui(
                ui.ctx(),
                &rt.layout,
                &mut self.sim,
                &self.views,
                &mut self.tool,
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
            }
        }

        let surface_w = rt.gpu.surface_config.width;
        let surface_h = rt.gpu.surface_config.height;
        let surface_size = [surface_w as f32, surface_h as f32];

        let pointer_uv = self.canvas_input.pointer_uv.unwrap_or([-1.0, -1.0]);
        let brush_radius_uv = (self.tool.active_brush_radius_px()
            / rt.layout.sim_viewport.w.max(1.0))
        .clamp(0.01, 0.25);
        let accent_rgb = self.tool.accent_rgb_f32();
        let base_flags =
            (u32::from(self.canvas_input.lmb_down)) | (u32::from(self.canvas_input.rmb_down) << 1);

        let mut panel_uniforms = Vec::with_capacity(5);
        let main_px = rt.layout.sim_viewport.scale(ppp);
        panel_uniforms.push(PanelUniform {
            rect_px: [main_px.x, main_px.y, main_px.w, main_px.h],
            surface_size,
            corner_radius_px: 20.0 * ppp,
            view_mode: self.views.main as u32,
            pointer_uv,
            brush_radius_uv,
            time_sec: rt.sim_time_sec,
            accent_rgb,
            flags: base_flags | 4,
        });

        for (i, card_opt) in rt.layout.diag_cards.iter().enumerate() {
            let Some(card) = card_opt else { continue };
            let px = card.scale(ppp);
            panel_uniforms.push(PanelUniform {
                rect_px: [px.x, px.y, px.w, px.h],
                surface_size,
                corner_radius_px: 12.0 * ppp,
                view_mode: self.views.diag_slots[i] as u32,
                pointer_uv,
                brush_radius_uv,
                time_sec: rt.sim_time_sec,
                accent_rgb,
                flags: base_flags,
            });
        }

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

        rt.renderer.render_frame(
            &rt.gpu.device,
            &rt.gpu.queue,
            &view,
            surface_w,
            surface_h,
            ppp,
            &panel_uniforms,
            &rt.egui_ctx,
            full_output,
        );

        rt.gpu.queue.present(frame);

        let _elapsed = rt.start_time.elapsed();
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
        let renderer = Renderer::new(&gpu.device, gpu.surface_config.format);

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
            "[GasLab] Startup: {} ({:?}) | VEL {} | TRACER {} | Solver: {:?} | FIXED_DT: {:.5}s | MAX_SUBSTEPS: {}",
            gpu.adapter_info.name,
            gpu.adapter_info.backend,
            self.sim.vel_grid,
            self.sim.tracer_grid,
            self.sim.pressure_solver,
            FIXED_DT,
            MAX_SUBSTEPS,
        );

        let now = Instant::now();
        self.runtime = Some(RuntimeState {
            window,
            gpu,
            renderer,
            egui_ctx,
            egui_state,
            layout,
            start_time: now,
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
                        self.canvas_input.lmb_down = pressed;
                        self.canvas_input.drag_origin_uv = if pressed {
                            self.canvas_input.pointer_uv
                        } else {
                            None
                        };
                    }
                    MouseButton::Right => {
                        self.canvas_input.rmb_down = pressed;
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
