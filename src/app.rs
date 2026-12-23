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
    MIN_WINDOW_WIDTH,
};
use crate::fluid::GpuFluid;
use crate::fluid::fields::GridDims;
use crate::gpu::GpuContext;
use crate::input::{PendingClears, apply_ui_action, handle_key_code};
use crate::layout::WorkspaceLayout;
use crate::render::Renderer;
use crate::render::panels::build_panel_uniforms;
use crate::session::AppSession;
use crate::ui;
use crate::ui::state::RightTab;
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
    s: AppSession,
}

impl App {
    pub fn new() -> Self {
        Self::default()
    }

    fn render(&mut self) {
        let Some(rt) = self.runtime.as_mut() else {
            return;
        };

        rt.fluid.poll_stats(&rt.gpu.device);

        // Rebuild GPU fluid buffers cleanly if user changed resolution preset in Tune
        let target_dims = GridDims::new(self.s.sim.vel_grid, self.s.sim.tracer_grid);
        if rt.fluid.dims() != target_dims {
            println!(
                "[GasLab] Rebuilding fluid grid: VEL {} | TRACER {}",
                target_dims.vel_n, target_dims.tracer_n
            );
            rt.fluid = GpuFluid::new(&rt.gpu.device, target_dims);
            rt.fluid.solver_mode = self.s.sim.solver_mode;
            rt.fluid.pressure_solver = self.s.sim.pressure_solver;
            rt.fluid.boundary = self.s.scene.boundary.clone();
            rt.renderer.rebind_fields(
                &rt.gpu.device,
                &rt.fluid.buffers,
                &rt.fluid.solid_uniform_buf,
                &rt.fluid.boundary_uniform_buf,
            );
        }
        let mode_changed = rt.fluid.solver_mode != self.s.sim.solver_mode;
        rt.fluid.solver_mode = self.s.sim.solver_mode;
        rt.fluid.pressure_solver = self.s.sim.pressure_solver;
        rt.fluid.viscosity = self.s.sim.viscosity;
        rt.fluid.boundary = self.s.scene.boundary.clone();
        rt.fluid.domain_m = self.s.projects.active.domain_length_m;
        let frame_step_dt = rt.fluid.step_dt();

        let now = Instant::now();
        let dt = now
            .duration_since(rt.last_frame)
            .as_secs_f32()
            .clamp(1e-4, 0.25);
        rt.last_frame = now;
        rt.fps_ema = rt.fps_ema * 0.9 + (1.0 / dt) * 0.1;
        self.s.ui.tick_toast(dt);
        if let Some(notice) = self.s.scene.notice.take() {
            self.s.ui.show_toast(notice);
        }

        let mut substeps = 0u32;
        if !self.s.sim.paused {
            rt.sim_accumulator = (rt.sim_accumulator + dt).min(FIXED_DT * MAX_SUBSTEPS as f32);
            while rt.sim_accumulator >= FIXED_DT && substeps < MAX_SUBSTEPS {
                rt.sim_accumulator -= FIXED_DT;
                substeps += 1;
            }
            self.s.sim_time += frame_step_dt * substeps as f32;
        }
        self.s.scene.tick_rainbow_emitters(self.s.sim_time);

        let size = rt.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        let ppp = rt.window.scale_factor() as f32;
        rt.layout = WorkspaceLayout::compute_with_panes(
            size.width as f32 / ppp,
            size.height as f32 / ppp,
            self.s.ui.left_open,
            self.s.ui.right_open,
            self.s.ui.right_tab == RightTab::Lenses,
        );

        if let Some(pt) = self.s.canvas_input.pointer_pt {
            self.s.canvas_input.pointer_uv = if self.s.pointer_over_ui {
                None
            } else {
                rt.layout.map_pointer_to_sim(pt)
            };
        }

        let stats = rt.fluid.cached_stats();
        let sim_side_pt = rt.layout.sim_viewport.w;
        let emitter_preview =
            self.s
                .canvas_input
                .active_emitter_preview(&self.s.tool, sim_side_pt, self.s.sim_time);
        let hovered_emitter = self
            .s
            .canvas_input
            .hovered_emitter(&self.s.tool, &self.s.scene.emitters);
        let raw_input = rt.egui_state.take_egui_input(&rt.window);
        let mut ui_out = None;
        let full_output = rt.egui_ctx.run_ui(raw_input, |ui| {
            ui_out = Some(ui::build_ui(
                ui.ctx(),
                &rt.layout,
                &mut self.s.sim,
                &self.s.views,
                &mut self.s.tool,
                &mut self.s.scene,
                &mut self.s.ui,
                &mut self.s.projects,
                self.s.history.can_undo(),
                emitter_preview,
                hovered_emitter,
                stats,
                rt.fps_ema,
                self.s.sim_time,
            ));
        });

        rt.egui_state
            .handle_platform_output(&rt.window, full_output.platform_output.clone());

        let mut pending_actions = Vec::new();
        if let Some(out) = ui_out {
            self.s.pointer_over_ui = out.pointer_over_ui;
            pending_actions = out.actions;
            if self.s.pointer_over_ui {
                self.s.canvas_input.pointer_uv = None;
                self.s.prev_sim_uv = None;
            }
        }

        let dims = rt.fluid.dims();
        let source_step = (substeps > 0).then(|| {
            self.s.canvas_input.build_source_uniform(
                &self.s.tool,
                &mut self.s.prev_sim_uv,
                dims,
                sim_side_pt,
                substeps,
                self.s.sim_time,
                self.s.sim.solver_mode,
            )
        });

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

        if let Some(recipe) = self.s.pending_recipe.take() {
            recipe.apply(
                &mut self.s.sim,
                &mut self.s.views,
                &mut rt.fluid,
                &mut self.s.scene,
                &mut encoder,
            );
            self.s.history.reset_to(&self.s.scene);
            self.s.pending = PendingClears::default();
        } else {
            if mode_changed {
                rt.fluid.clear_flow(&mut encoder);
                rt.fluid.clear_temperature(&mut encoder);
            }
            self.s
                .pending
                .apply(&mut rt.fluid, &mut self.s.scene, &mut encoder);
        }
        if !self.s.canvas_input.is_dragging() {
            self.s.history.commit_if_changed(&self.s.scene);
        }

        rt.fluid.boundary = self.s.scene.boundary.clone();
        self.s.scene.sync_solid_flags();
        self.s
            .canvas_input
            .update_solid_drag_velocities(&mut self.s.scene, substeps);

        let preview = self.s.canvas_input.active_solid_preview(&self.s.tool);
        rt.fluid.domain_m = self.s.projects.active.domain_length_m;
        rt.fluid.write_solid_uniform(
            &rt.gpu.queue,
            frame_step_dt,
            self.s.tool.solid_soft_landing_ms * 0.001,
            &self.s.scene.shapes,
            preview,
        );
        rt.fluid
            .write_emitter_uniform(&rt.gpu.queue, frame_step_dt, &self.s.scene.emitters);
        let bc_hover = self.s.canvas_input.active_boundary_hover(&self.s.tool);
        let bc_sel = self.s.scene.selected_boundary_idx();
        rt.fluid
            .write_boundary_uniform(&rt.gpu.queue, bc_hover, bc_sel);

        rt.fluid.probe_uv = self.s.canvas_input.pointer_uv.unwrap_or([-1.0, -1.0]);
        if let Some((src_uniform, has_source)) = source_step {
            rt.fluid.write_step_uniforms(
                &rt.gpu.queue,
                FIXED_DT,
                self.s.sim.vorticity,
                self.s.sim.buoyancy,
                self.s.sim.temp_relax,
                src_uniform,
            );
            for _ in 0..substeps {
                rt.fluid.encode_step(
                    &mut encoder,
                    self.s.sim.vorticity,
                    self.s.sim.buoyancy,
                    has_source,
                );
            }
            rt.fluid.schedule_stats_copy(&mut encoder);
        } else {
            // Even when paused, refresh the 64B live physics probe under the cursor.
            rt.fluid.write_step_uniforms(
                &rt.gpu.queue,
                FIXED_DT,
                self.s.sim.vorticity,
                self.s.sim.buoyancy,
                self.s.sim.temp_relax,
                crate::fluid::fields::SourceUniform::default(),
            );
            rt.fluid
                .write_boundary_uniform(&rt.gpu.queue, bc_hover, bc_sel);
            rt.fluid.encode_reduce(&mut encoder);
            rt.fluid.schedule_stats_copy(&mut encoder);
        }

        let panel_uniforms = build_panel_uniforms(
            &rt.layout,
            &self.s.views,
            [dims.vel_n, dims.tracer_n],
            ppp,
            self.s.canvas_input.pointer_uv.unwrap_or([-1.0, -1.0]),
            (self.s.tool.active_brush_radius_px() / sim_side_pt.max(1.0)).clamp(0.01, 0.25),
            (self.s.sim.refraction_pct / 100.0).clamp(0.0, 1.0),
            self.s.sim.bloom.clamp(0.0, 1.0),
            self.s
                .tool
                .accent_rgb_f32(self.s.canvas_input.rmb_down, self.s.sim_time),
            self.s.canvas_input.panel_flags(
                &self.s.tool,
                self.s.sim.tone_map,
                self.s.sim.solver_mode,
                self.s.ui.chamber_mode.is_light(),
            ),
        );
        let clear_color = Palette::for_scheme(self.s.ui.color_scheme).clear_color_wgpu();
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
            theme_changed |= apply_ui_action(action, &mut self.s.action_ctx());
        }
        if theme_changed {
            ui::theme::apply_theme(&egui_ctx, self.s.ui.color_scheme);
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
        let dims = GridDims::new(self.s.sim.vel_grid, self.s.sim.tracer_grid);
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
        ui::theme::apply_theme(&egui_ctx, self.s.ui.color_scheme);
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
            "[GasLab] Startup: {} ({:?}) | VEL {} | TRACER {} | {:?}",
            gpu.adapter_info.name,
            gpu.adapter_info.backend,
            self.s.sim.vel_grid,
            self.s.sim.tracer_grid,
            self.s.sim.pressure_solver,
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
                self.s.canvas_input.pointer_pt = Some(pt);
                self.s.canvas_input.pointer_uv = (!egui_resp.consumed && !self.s.pointer_over_ui)
                    .then(|| rt.layout.map_pointer_to_sim(pt))
                    .flatten();
                self.s
                    .canvas_input
                    .handle_cursor_moved(&self.s.tool, &mut self.s.scene);
            }
            WindowEvent::CursorLeft { .. } => {
                self.s.canvas_input.pointer_pt = None;
                self.s.canvas_input.pointer_uv = None;
                self.s.prev_sim_uv = None;
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                let over_ui = egui_resp.consumed || self.s.pointer_over_ui;
                if pressed && !over_ui && self.s.ui.any_popover_open() {
                    self.s.ui.close_popovers();
                    return;
                }
                if pressed && (over_ui || self.s.canvas_input.pointer_uv.is_none()) {
                    return;
                }
                self.s.canvas_input.handle_mouse_button(
                    &mut self.s.tool,
                    &mut self.s.scene,
                    &mut self.s.prev_sim_uv,
                    rt.layout.sim_viewport.w,
                    self.s.sim_time,
                    button,
                    pressed,
                );
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if egui_resp.consumed || self.s.pointer_over_ui {
                    return;
                }
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) / 32.0,
                };
                if lines.abs() > 0.0 {
                    self.s.canvas_input.handle_mouse_wheel(
                        &mut self.s.tool,
                        &mut self.s.scene,
                        lines,
                        rt.layout.sim_viewport.w,
                    );
                }
            }
            WindowEvent::ModifiersChanged(mods) => self.s.modifiers = mods.state(),
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed
                    && !event.repeat
                    && !egui_resp.consumed
                    && !rt.egui_ctx.egui_wants_keyboard_input()
                    && let PhysicalKey::Code(code) = event.physical_key
                {
                    handle_key_code(code, self.s.modifiers, &mut self.s.action_ctx());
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
