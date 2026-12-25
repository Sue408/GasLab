use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::PhysicalKey;
use winit::window::{Theme, Window, WindowId};

use crate::config::{
    DEFAULT_WINDOW_HEIGHT, DEFAULT_WINDOW_WIDTH, MIN_WINDOW_HEIGHT, MIN_WINDOW_WIDTH,
};
use crate::fluid::GpuFluid;
use crate::fluid::fields::GridDims;
use crate::gpu::GpuContext;
use crate::input::handle_key_code;
use crate::layout::WorkspaceLayout;
use crate::render::Renderer;
use crate::session::AppSession;
use crate::ui;

pub(crate) mod frame;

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
    anim_time: f32,
    sim_accumulator: f32,
    window_shown: bool,
    hidden_frames: u8,
    smoothed_force: Option<(usize, crate::fluid::forces::SolidForceGpu)>,
    bloom_cap: Option<(u32, u32)>,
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
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.runtime.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("GasLab")
            .with_visible(false)
            .with_theme(Some(Theme::Dark))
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
            anim_time: 0.0,
            sim_accumulator: 0.0,
            window_shown: false,
            hidden_frames: 0,
            smoothed_force: None,
            bloom_cap: None,
        });

        // Pre-render 2 settled frames (font atlas + layout convergence) into the swapchain
        // before revealing the window so startup never flashes unrendered white/black frames.
        self.render();
        self.render();
        if let Some(rt) = self.runtime.as_mut()
            && !rt.window_shown
        {
            rt.window.set_visible(true);
            rt.window.focus_window();
            rt.window_shown = true;
        }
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
                self.s.canvas_input.pointer_uv = (!egui_resp.consumed)
                    .then(|| rt.layout.map_pointer_to_sim(pt))
                    .flatten();
                self.s
                    .canvas_input
                    .handle_cursor_moved(&self.s.tool, &mut self.s.scene);
            }
            WindowEvent::CursorLeft { .. } => {
                self.s.cancel_pointer_interaction();
            }
            WindowEvent::Focused(false) => {
                self.s.on_focus_lost();
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                let current_uv = self
                    .s
                    .canvas_input
                    .pointer_pt
                    .and_then(|pt| rt.layout.map_pointer_to_sim(pt));
                let over_ui = egui_resp.consumed || current_uv.is_none();
                if pressed && !over_ui && self.s.ui.any_popover_open() {
                    self.s.ui.close_popovers();
                    return;
                }
                if pressed && over_ui {
                    return;
                }
                if !over_ui {
                    self.s.canvas_input.pointer_uv = current_uv;
                }
                if pressed && button == winit::event::MouseButton::Left && !over_ui {
                    self.s.canvas_input.record_paint_click(self.s.tool.active);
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
