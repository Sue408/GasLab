use std::time::Instant;

use crate::config::{FIXED_DT, MAX_SUBSTEPS};
use crate::fluid::GpuFluid;
use crate::fluid::fields::GridDims;
use crate::input::{PendingClears, apply_ui_action};
use crate::layout::WorkspaceLayout;
use crate::render::panels::build_panel_uniforms;
use crate::ui;
use crate::ui::state::RightTab;
use crate::ui::theme::Palette;

use super::App;

impl App {
    pub(super) fn render(&mut self) {
        let Some(rt) = self.runtime.as_mut() else {
            return;
        };

        rt.fluid.poll_stats(&rt.gpu.device);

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
            self.s.canvas_input.pointer_uv = rt.layout.map_pointer_to_sim(pt);
        }

        self.s.ui.f16_available = rt.fluid.f16_supported();
        if !self.s.ui.f16_available {
            self.s.sim.approx_visual_f16 = false;
        }
        self.s
            .projects
            .sync_active_highlight(&self.s.sim, &self.s.views, &self.s.scene);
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
        let mut full_output = rt.egui_ctx.run_ui(raw_input, |ui| {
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
            } else if let Some(pt) = self.s.canvas_input.pointer_pt {
                self.s.canvas_input.pointer_uv = rt.layout.map_pointer_to_sim(pt);
            }
        }
        self.s
            .projects
            .sync_active_highlight(&self.s.sim, &self.s.views, &self.s.scene);

        // Apply UI actions before any early surface failure path so they are never dropped.
        let mut theme_changed = false;
        for action in pending_actions {
            theme_changed |= apply_ui_action(action, &mut self.s.action_ctx());
        }
        if theme_changed {
            ui::theme::apply_theme(&rt.egui_ctx, self.s.ui.color_scheme);
        }

        // Texture deltas must survive a failed surface acquisition.
        rt.renderer.apply_textures(
            &rt.gpu.device,
            &rt.gpu.queue,
            &mut full_output.textures_delta,
        );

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
        rt.fluid.tracer_single_pass = self.s.sim.approx_tracer_single_pass;

        let frame = match rt.gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                rt.gpu.reconfigure();
                self.s.cancel_pointer_interaction();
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
            self.s
                .projects
                .capture_live_baseline(&self.s.sim, &self.s.views, &self.s.scene);
        } else {
            if mode_changed {
                rt.fluid.clear_flow(&mut encoder);
                rt.fluid.clear_temperature(&mut encoder);
            }
            self.s
                .pending
                .apply(&mut rt.fluid, &mut self.s.scene, &mut encoder);
        }
        rt.fluid.solver_mode = self.s.sim.solver_mode;
        rt.fluid.pressure_solver = self.s.sim.pressure_solver;
        rt.fluid.viscosity = self.s.sim.viscosity;
        rt.fluid.boundary = self.s.scene.boundary.clone();
        rt.fluid.domain_m = self.s.projects.active.domain_length_m;
        rt.fluid.tracer_single_pass = self.s.sim.approx_tracer_single_pass;
        let want_f16 = self.s.sim.approx_visual_f16 && self.s.ui.f16_available;
        if rt.fluid.tracer_f16 != want_f16 {
            rt.fluid.set_tracer_f16(&mut encoder, want_f16);
        }
        let frame_step_dt = rt.fluid.step_dt();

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

        let mut pending_input = self.s.canvas_input.clone();
        if self.s.sim.paused {
            pending_input.pending_clicks.clear();
        }
        let mut pending_prev_sim_uv = self.s.prev_sim_uv;
        pending_input.update_solid_drag_velocities(&mut self.s.scene, substeps);
        let dims = rt.fluid.dims();
        let source_step = (substeps > 0).then(|| {
            pending_input.build_source_uniform(
                &self.s.tool,
                &mut pending_prev_sim_uv,
                dims,
                sim_side_pt,
                substeps,
                self.s.sim_time,
                self.s.sim.solver_mode,
            )
        });
        if !self.s.canvas_input.is_dragging() {
            self.s.history.commit_if_changed(&self.s.scene);
        }

        rt.fluid.boundary = self.s.scene.boundary.clone();
        self.s.scene.sync_solid_flags();
        let preview = pending_input.active_solid_preview(&self.s.tool);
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
        let bc_hover = pending_input.active_boundary_hover(&self.s.tool);
        let bc_sel = self.s.scene.selected_boundary_idx();
        rt.fluid
            .write_boundary_uniform(&rt.gpu.queue, bc_hover, bc_sel);

        rt.fluid.probe_uv = pending_input.pointer_uv.unwrap_or([-1.0, -1.0]);
        if let Some((src_uniform, has_source)) = source_step {
            rt.fluid.write_step_uniforms(
                &rt.gpu.queue,
                FIXED_DT,
                self.s.sim.vorticity,
                self.s.sim.buoyancy,
                self.s.sim.temp_relax,
                src_uniform,
            );
            for s in 0..substeps {
                let update_tracer = !self.s.sim.approx_tracer_once_per_frame || s + 1 == substeps;
                rt.fluid.encode_step_visual(
                    &mut encoder,
                    self.s.sim.vorticity,
                    self.s.sim.buoyancy,
                    has_source,
                    update_tracer,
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
            pending_input.pointer_uv.unwrap_or([-1.0, -1.0]),
            (self.s.tool.active_brush_radius_px() / sim_side_pt.max(1.0)).clamp(0.01, 0.25),
            (self.s.sim.refraction_pct / 100.0).clamp(0.0, 1.0),
            self.s.sim.bloom.clamp(0.0, 1.0),
            self.s
                .tool
                .accent_rgb_f32(pending_input.rmb_down, self.s.sim_time),
            pending_input.panel_flags(
                &self.s.tool,
                self.s.sim.tone_map,
                self.s.sim.solver_mode,
                self.s.ui.chamber_mode.is_light(),
            ) | (u32::from(self.s.sim.approx_hdr_half_res) << 9)
                | (u32::from(rt.fluid.tracer_f16) << 10),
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
        self.s.canvas_input = pending_input;
        self.s.prev_sim_uv = pending_prev_sim_uv;
        rt.fluid.begin_stats_map();
        rt.renderer.free_textures(&freed_textures);
        rt.renderer.free_pending_textures();
        rt.gpu.queue.present(frame);
    }
}
