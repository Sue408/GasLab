use std::time::Instant;

use crate::config::{FIXED_DT, MAX_SUBSTEPS};
use crate::fluid::GpuFluid;
use crate::fluid::fields::GridDims;
use crate::input::PendingClears;
use crate::layout::WorkspaceLayout;
use crate::render::panels::build_panel_uniforms;
use crate::render::particles::PivFrameConfig;
use crate::ui;
use crate::ui::state::RightTab;
use crate::ui::theme::Palette;

#[allow(clippy::too_many_arguments)]
pub(crate) fn rebuild_fluid_if_dims_changed(
    device: &wgpu::Device,
    fluid: &mut GpuFluid,
    renderer: &mut crate::render::Renderer,
    target_dims: GridDims,
    solver_mode: crate::config::SolverMode,
    pressure_solver: crate::config::PressureSolverKind,
    viscosity: f32,
    domain_m: f32,
    tracer_single_pass: bool,
    boundary: &crate::fluid::boundary::BoundaryConfig,
) -> bool {
    if fluid.dims() == target_dims {
        return false;
    }
    println!(
        "[GasLab] Rebuilding fluid grid: VEL {} | TRACER {}",
        target_dims.vel_n, target_dims.tracer_n
    );
    *fluid = GpuFluid::new(device, target_dims);
    fluid.solver_mode = solver_mode;
    fluid.pressure_solver = pressure_solver;
    fluid.viscosity = viscosity;
    fluid.boundary = boundary.clone();
    fluid.domain_m = domain_m;
    fluid.tracer_single_pass = tracer_single_pass;
    renderer.rebind_fields(
        device,
        &fluid.buffers,
        &fluid.solid_uniform_buf,
        &fluid.boundary_uniform_buf,
    );
    true
}

/// Returns `(advection_dt, age_dt)` for PIV particles.
/// Advection follows the simulation time actually consumed this frame; age/lifetime follows wall time.
pub(super) fn piv_timing(
    frame_step_dt: f32,
    substeps: u32,
    paused: bool,
    wall_dt: f32,
) -> (f32, f32) {
    if paused {
        (0.0, 0.0)
    } else {
        (frame_step_dt * substeps as f32, wall_dt)
    }
}

/// GI is only consumed by Tracer panels: the main viewport or a visible Lenses diagnostic card.
pub(super) fn gi_has_consumer(
    sim: &crate::config::SimConfig,
    views: &crate::config::ViewLayoutState,
    layout: &WorkspaceLayout,
) -> bool {
    if !sim.gi_enabled {
        return false;
    }
    if views.main == crate::config::ViewKind::Tracer {
        return true;
    }
    layout.diag_cards.iter().any(Option::is_some)
        && views.diag_slots.contains(&crate::config::ViewKind::Tracer)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AcquireDecision {
    Present,
    ReconfigureAndCancel,
    Retry,
    Validation,
}

pub(super) fn surface_acquire_decision(result: &wgpu::CurrentSurfaceTexture) -> AcquireDecision {
    use wgpu::CurrentSurfaceTexture as R;
    match result {
        R::Success(_) | R::Suboptimal(_) => AcquireDecision::Present,
        R::Outdated | R::Lost => AcquireDecision::ReconfigureAndCancel,
        R::Timeout | R::Occluded => AcquireDecision::Retry,
        R::Validation => AcquireDecision::Validation,
    }
}

use super::App;

impl App {
    pub(super) fn render(&mut self) {
        let Some(rt) = self.runtime.as_mut() else {
            return;
        };

        rt.fluid.poll_stats(&rt.gpu.device);
        if let Some(msg) = rt.fluid.take_solid_force_error() {
            eprintln!("[GasLab] {msg}");
            self.s.ui.show_toast(msg);
        }

        let now = Instant::now();
        let dt = now
            .duration_since(rt.last_frame)
            .as_secs_f32()
            .clamp(1e-4, 0.25);
        rt.last_frame = now;
        rt.fps_ema = rt.fps_ema * 0.9 + (1.0 / dt) * 0.1;
        if !self.s.sim.paused {
            rt.anim_time += dt;
        }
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
        self.s.sync_project_after_actions();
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
        let selected_solid_force = self.s.scene.selected_solid_idx().and_then(|idx| {
            let raw = rt.fluid.cached_solid_force(idx)?;
            let smoothed = match rt.smoothed_force {
                Some((prev_idx, prev)) if prev_idx == idx && !self.s.sim.paused => {
                    let a = 0.25_f32;
                    crate::fluid::forces::SolidForceGpu {
                        fx: prev.fx + (raw.fx - prev.fx) * a,
                        fy: prev.fy + (raw.fy - prev.fy) * a,
                        torque: prev.torque + (raw.torque - prev.torque) * a,
                        ref_len: raw.ref_len,
                    }
                }
                _ => raw,
            };
            rt.smoothed_force = Some((idx, smoothed));
            Some(smoothed)
        });
        if selected_solid_force.is_none() {
            rt.smoothed_force = None;
        }
        let raw_input = rt.egui_state.take_egui_input(&rt.window);
        let mut ui_out = None;
        let mut ui_using_pointer = false;
        let mut full_output = rt.egui_ctx.run_ui(raw_input, |ui| {
            ui_out = Some(ui::build_ui(
                ui.ctx(),
                &rt.layout,
                &self.s.sim,
                &self.s.views,
                &self.s.tool,
                &self.s.scene,
                &mut self.s.ui,
                &self.s.projects,
                self.s.history.can_undo(),
                emitter_preview,
                hovered_emitter,
                selected_solid_force,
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
            ui_using_pointer = out.ui_using_pointer;
            pending_actions = out.actions;
            if self.s.pointer_over_ui {
                self.s.canvas_input.pointer_uv = None;
                self.s.prev_sim_uv = None;
            } else if let Some(pt) = self.s.canvas_input.pointer_pt {
                self.s.canvas_input.pointer_uv = rt.layout.map_pointer_to_sim(pt);
            }
        }
        // Apply UI actions before any early surface failure path so they are never dropped.
        let theme_changed = self.s.apply_actions(pending_actions);
        if theme_changed {
            ui::theme::apply_theme(&rt.egui_ctx, self.s.ui.color_scheme);
        }
        self.s.ui_pointer_active = ui_using_pointer;
        self.s.commit_scene_if_idle();
        self.s.sync_project_after_actions();

        // Texture deltas must survive a failed surface acquisition.
        rt.renderer.apply_textures(
            &rt.gpu.device,
            &rt.gpu.queue,
            &mut full_output.textures_delta,
        );

        let target_dims = GridDims::new(self.s.sim.vel_grid, self.s.sim.tracer_grid);
        rebuild_fluid_if_dims_changed(
            &rt.gpu.device,
            &mut rt.fluid,
            &mut rt.renderer,
            target_dims,
            self.s.sim.solver_mode,
            self.s.sim.pressure_solver,
            self.s.sim.viscosity,
            self.s.projects.active.domain_length_m,
            self.s.sim.approx_tracer_single_pass,
            &self.s.scene.boundary,
        );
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
            other => {
                match surface_acquire_decision(&other) {
                    AcquireDecision::ReconfigureAndCancel => {
                        rt.gpu.reconfigure();
                        self.s.cancel_pointer_interaction();
                    }
                    AcquireDecision::Retry => {}
                    AcquireDecision::Validation => {
                        panic!("wgpu surface validation error while acquiring texture");
                    }
                    AcquireDecision::Present => unreachable!("present decision carries a texture"),
                }
                return;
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

        let mut reset_piv = false;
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
            rt.renderer.reset_particles();
            reset_piv = true;
        } else {
            if mode_changed {
                rt.fluid.clear_flow(&mut encoder);
                rt.fluid.clear_temperature(&mut encoder);
                reset_piv = true;
            }
            if self.s.pending.flow {
                reset_piv = true;
            }
            self.s
                .pending
                .apply(&mut rt.fluid, &mut self.s.scene, &mut encoder);
        }
        if reset_piv {
            self.s.sim_time = 0.0;
            rt.anim_time = 0.0;
            self.s.scene.rearm_one_shot_emitters();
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
        if substeps > 0 && !self.s.sim.paused {
            let rigid_dt = frame_step_dt * substeps as f32;
            let forces = rt.fluid.take_solid_forces();
            crate::fluid::rigid_body::step_rigid_bodies(
                &mut self.s.scene.shapes,
                forces,
                rigid_dt,
                pending_input.dragged_solid_idx(),
            );
            if pending_input.dragged_solid_idx().is_none() && !self.s.scene_edit_pending {
                self.s.history.sync_dynamic_poses(&self.s.scene);
            }
        }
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
        self.s.commit_scene_if_idle();

        rt.fluid.boundary = self.s.scene.boundary.clone();
        self.s.scene.sync_solid_flags();
        let preview = pending_input.active_solid_preview(&self.s.tool);
        rt.fluid.domain_m = self.s.projects.active.domain_length_m;
        rt.fluid.write_solid_uniform(
            &rt.gpu.queue,
            self.s.tool.solid_soft_landing_ms * 0.001,
            &self.s.scene.shapes,
            preview,
        );
        rt.fluid.write_emitter_uniform_at(
            &rt.gpu.queue,
            frame_step_dt,
            self.s.sim_time,
            &self.s.scene.emitters,
        );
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

        let optics_mode =
            self.s.sim.canvas_style.gpu_id() | (u32::from(self.s.sim.lic_all_views) << 8);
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
            pending_input.panel_flags(&self.s.tool, self.s.sim.tone_map, self.s.sim.solver_mode)
                | (u32::from(self.s.sim.approx_hdr_half_res) << 9)
                | (u32::from(rt.fluid.tracer_f16) << 10)
                | (u32::from(self.s.ui.clean_view) << 11),
            rt.anim_time,
            self.s.sim.lic_strength.clamp(0.0, 1.0),
            optics_mode,
        );
        let main_rect = panel_uniforms[0].rect_px;
        let (piv_dt, piv_age_dt) = piv_timing(frame_step_dt, substeps, self.s.sim.paused, dt);
        let piv_cfg = PivFrameConfig {
            enabled: self.s.sim.piv_enabled,
            count_k: self.s.sim.piv_count_k,
            style: self.s.sim.piv_style,
            trail: self.s.sim.piv_trail,
            inertia: self.s.sim.piv_inertia,
            dt: piv_dt,
            age_dt: piv_age_dt,
            max_speed: stats.max_velocity,
            time_sec: rt.anim_time,
            vel_n: dims.vel_n,
            paused: self.s.sim.paused,
            is_light: self.s.sim.canvas_style.is_light(),
            reset: reset_piv,
            rect_px: main_rect,
            corner_radius_px: panel_uniforms[0].corner_radius_px,
        };
        let gi_cfg = crate::render::radiance::GiFrameConfig {
            enabled: gi_has_consumer(&self.s.sim, &self.s.views, &rt.layout),
            chamber_light: self.s.sim.gi_chamber_light,
            shadow_depth: self.s.sim.gi_shadow_depth,
            fire_gi: self.s.sim.gi_fire_gain,
            vel_n: dims.vel_n,
            tracer_n: dims.tracer_n,
            is_compressible: self.s.sim.solver_mode == crate::config::SolverMode::Compressible,
            use_f16: rt.fluid.tracer_f16,
        };
        let clear_color = Palette::for_scheme(self.s.ui.color_scheme)
            .clear_color_wgpu(rt.gpu.surface_config.format.is_srgb());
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
            Some(piv_cfg),
            Some(gi_cfg),
        );

        rt.gpu.queue.submit(
            extra_cmds
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        let bloom_cap = rt.renderer.bloom_cap_warning();
        if bloom_cap != rt.bloom_cap {
            if let Some((w, h)) = bloom_cap {
                self.s.ui.show_toast(format!(
                    "HDR/Bloom capped at {}×{} px (requested {w}×{h})",
                    crate::render::bloom::MAX_HDR_DIM,
                    crate::render::bloom::MAX_HDR_DIM
                ));
            }
            rt.bloom_cap = bloom_cap;
        }
        self.s.canvas_input = pending_input;
        self.s.prev_sim_uv = pending_prev_sim_uv;
        rt.fluid.begin_stats_map();
        rt.renderer.free_textures(&freed_textures);
        rt.renderer.free_pending_textures();
        rt.gpu.queue.present(frame);
        if !rt.window_shown {
            rt.hidden_frames = rt.hidden_frames.saturating_add(1);
            if rt.hidden_frames >= 2 {
                let _ = rt.gpu.device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                });
                rt.window.set_visible(true);
                rt.window.focus_window();
                rt.window_shown = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SolverMode;
    use crate::input::{CanvasInputState, PendingClears};
    use crate::session::AppSession;
    use crate::ui::UiAction;

    #[test]
    fn surface_acquire_failures_classify_to_state_machine_outcomes() {
        use wgpu::CurrentSurfaceTexture as R;
        assert_eq!(
            surface_acquire_decision(&R::Outdated),
            AcquireDecision::ReconfigureAndCancel
        );
        assert_eq!(
            surface_acquire_decision(&R::Lost),
            AcquireDecision::ReconfigureAndCancel
        );
        assert_eq!(
            surface_acquire_decision(&R::Timeout),
            AcquireDecision::Retry
        );
        assert_eq!(
            surface_acquire_decision(&R::Occluded),
            AcquireDecision::Retry
        );
        assert_eq!(
            surface_acquire_decision(&R::Validation),
            AcquireDecision::Validation
        );
    }

    #[test]
    fn surface_retry_keeps_ui_actions_and_pending_input_until_a_frame_presents() {
        let mut session = AppSession {
            canvas_input: CanvasInputState {
                pointer_pt: Some([120.0, 160.0]),
                pointer_uv: Some([0.3, 0.4]),
                ..Default::default()
            },
            ..Default::default()
        };
        session.canvas_input.record_paint_click(session.tool.active);
        session.canvas_input.lmb_down = true;

        // UI actions from the frame are applied before surface acquisition can fail.
        let theme_changed = session.apply_actions(vec![
            UiAction::ClearTracer,
            UiAction::TogglePause,
            UiAction::SetColorScheme(crate::ui::state::ColorScheme::Slate),
        ]);
        assert!(theme_changed);
        assert!(session.pending.tracer);
        assert!(session.sim.paused);

        // The frame builds source input from a clone; only a presented frame commits it.
        let mut pending_input = session.canvas_input.clone();
        let mut pending_prev_sim_uv = session.prev_sim_uv;
        let (_, has_source) = pending_input.build_source_uniform(
            &session.tool,
            &mut pending_prev_sim_uv,
            GridDims::new(64, 64),
            400.0,
            1,
            1.0,
            SolverMode::Incompressible,
        );
        assert!(has_source);

        // Timeout/Occluded returns without committing: queued clear and click survive.
        let decision = surface_acquire_decision(&wgpu::CurrentSurfaceTexture::Timeout);
        assert_eq!(decision, AcquireDecision::Retry);
        assert!(session.pending.tracer);
        assert_eq!(session.canvas_input.pending_clicks.len(), 1);
        assert!(session.canvas_input.lmb_down);

        // Committing after a successful present consumes the input edge.
        session.canvas_input = pending_input;
        session.prev_sim_uv = pending_prev_sim_uv;
        assert!(session.canvas_input.pending_clicks.is_empty());
    }

    #[test]
    fn surface_reconfigure_cancels_pointer_but_keeps_queued_clears() {
        let mut session = AppSession {
            canvas_input: CanvasInputState {
                lmb_down: true,
                drag: crate::input::DragMode::PaintBoundary,
                pointer_pt: Some([10.0, 20.0]),
                pointer_uv: Some([0.5, 0.5]),
                ..Default::default()
            },
            ..Default::default()
        };
        session.canvas_input.record_paint_click(session.tool.active);
        session.pending = PendingClears {
            tracer: true,
            ..Default::default()
        };
        session.prev_sim_uv = Some([0.2, 0.3]);

        let decision = surface_acquire_decision(&wgpu::CurrentSurfaceTexture::Lost);
        assert_eq!(decision, AcquireDecision::ReconfigureAndCancel);
        session.cancel_pointer_interaction();

        assert!(!session.canvas_input.lmb_down);
        assert_eq!(session.canvas_input.pointer_pt, None);
        assert_eq!(session.canvas_input.pointer_uv, None);
        assert!(session.canvas_input.pending_clicks.is_empty());
        assert_eq!(session.prev_sim_uv, None);
        assert!(
            session.pending.tracer,
            "reconfigure must not drop queued clears"
        );
    }

    #[test]
    fn piv_advection_uses_consumed_sim_time_and_age_uses_wall_time() {
        let step_dt = 1.0 / 512.0;
        assert_eq!(
            piv_timing(step_dt, 0, false, 1.0 / 144.0),
            (0.0, 1.0 / 144.0)
        );
        assert_eq!(
            piv_timing(step_dt, 2, false, 1.0 / 60.0),
            (step_dt * 2.0, 1.0 / 60.0)
        );
        assert_eq!(piv_timing(step_dt, 3, true, 1.0 / 60.0), (0.0, 0.0));
    }
    #[test]
    fn gi_runs_only_when_a_tracer_panel_can_consume_it() {
        let mut sim = crate::config::SimConfig::default();
        let mut views = crate::config::ViewLayoutState {
            main: crate::config::ViewKind::Pressure,
            diag_slots: [
                crate::config::ViewKind::Velocity,
                crate::config::ViewKind::Tracer,
                crate::config::ViewKind::Vorticity,
                crate::config::ViewKind::Temperature,
            ],
        };
        let lenses = WorkspaceLayout::compute_with_panes(1240.0, 880.0, true, true, true);
        let other_tab = WorkspaceLayout::compute_with_panes(1240.0, 880.0, true, true, false);
        assert!(gi_has_consumer(&sim, &views, &lenses));
        assert!(!gi_has_consumer(&sim, &views, &other_tab));

        views.diag_slots = [
            crate::config::ViewKind::Velocity,
            crate::config::ViewKind::Pressure,
            crate::config::ViewKind::Vorticity,
            crate::config::ViewKind::Temperature,
        ];
        assert!(!gi_has_consumer(&sim, &views, &lenses));

        views.main = crate::config::ViewKind::Tracer;
        assert!(gi_has_consumer(&sim, &views, &lenses));
        assert!(gi_has_consumer(&sim, &views, &other_tab));

        sim.gi_enabled = false;
        assert!(!gi_has_consumer(&sim, &views, &other_tab));
    }
}
