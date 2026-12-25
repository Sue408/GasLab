use winit::keyboard::{KeyCode, ModifiersState};

use crate::config::{CanvasStyle, SimConfig, SolverMode, ViewLayoutState};
use crate::fluid::GpuFluid;
use crate::fluid::boundary::{BoundaryConfig, BoundaryKind, InflowMode};
use crate::fluid::emitter::EmitterModMode;
use crate::history::UndoHistory;
use crate::input::CanvasInputState;
use crate::project::{ProjectRecipe, ProjectStore};
use crate::scales::MAX_SIM_VISCOSITY;
use crate::scene::{ClipboardItem, SceneObjects, Selection};
use crate::tool::{ToolKind, ToolState};
use crate::ui::UiAction;
use crate::ui::state::{RightTab, SceneAction, SimAction, ToolAction, UiState};

pub struct ActionCtx<'a> {
    pub sim: &'a mut SimConfig,
    pub views: &'a mut ViewLayoutState,
    pub tool: &'a mut ToolState,
    pub scene: &'a mut SceneObjects,
    pub clipboard: &'a mut Option<ClipboardItem>,
    pub ui: &'a mut UiState,
    pub projects: &'a mut ProjectStore,
    pub history: &'a mut UndoHistory,
    pub canvas_input: &'a mut CanvasInputState,
    pub prev_sim_uv: &'a mut Option<[f32; 2]>,
    pub pending: &'a mut PendingClears,
    pub pending_recipe: &'a mut Option<ProjectRecipe>,
    pub last_paste_uv: &'a mut Option<[f32; 2]>,
    pub paste_cascade: &'a mut u32,
    pub scene_edit_pending: &'a mut bool,
    pub sim_time: &'a mut f32,
}

fn normalize_tool_for_solver_mode(tool: &mut ToolState, mode: SolverMode) {
    if mode == SolverMode::Incompressible {
        tool.boundary_brush_mode = InflowMode::TotalPressurePlenum;
        if tool.emitter_mod_mode == EmitterModMode::Acoustic {
            tool.emitter_mod_mode = EmitterModMode::Continuous;
        }
    }
}

fn queue_recipe(c: &mut ActionCtx<'_>, recipe: ProjectRecipe, toast: String) {
    normalize_tool_for_solver_mode(c.tool, recipe.solver_mode);
    if recipe.prefers_dark_chamber && c.sim.canvas_style.is_light() {
        c.sim.canvas_style = CanvasStyle::Darkroom;
    }
    c.ui.note_open = true;
    c.ui.close_popovers();
    c.ui.show_toast(toast);
    *c.pending_recipe = Some(recipe);
    *c.last_paste_uv = None;
    *c.paste_cascade = 0;
    c.canvas_input.cancel_interaction();
    *c.prev_sim_uv = None;
}

fn select_tool(c: &mut ActionCtx<'_>, kind: ToolKind) {
    c.tool.active = kind;
    c.ui.clear_menu_open = false;
    c.canvas_input.cancel_interaction();
    c.scene.clear_solid_velocities();
    c.scene.retain_selection_for_tool(kind);
    *c.prev_sim_uv = None;
    c.projects.invalidate_active();
}

fn keep_selection_with_active_tool(c: &mut ActionCtx<'_>) {
    if c.scene.selection.is_some() && c.scene.selection_for_tool(c.tool.active).is_none() {
        c.tool.active = ToolKind::Select;
    }
}

fn notify_project_load_errors(c: &mut ActionCtx<'_>) {
    let n = c.projects.load_errors.len();
    if n > 0 {
        c.ui.show_toast(format!("{n} project file(s) could not be loaded"));
    }
}

fn apply_sim_action(action: SimAction, c: &mut ActionCtx<'_>) {
    match action {
        SimAction::SetDomainLength(v) => c.projects.active.domain_length_m = v,
        SimAction::SetViscosity(v) => c.sim.viscosity = v.clamp(0.0, MAX_SIM_VISCOSITY),
        SimAction::SetBuoyancy(v) => c.sim.buoyancy = v,
        SimAction::SetTempRelax(v) => c.sim.temp_relax = v,
        SimAction::SetVorticity(v) => c.sim.vorticity = v,
        SimAction::SetVelGrid(v) => c.sim.vel_grid = v,
        SimAction::SetTracerGrid(v) => c.sim.tracer_grid = v,
        SimAction::SetPressureSolver(v) => c.sim.pressure_solver = v,
        SimAction::SetRefractionPct(v) => c.sim.refraction_pct = v.clamp(0.0, 100.0),
        SimAction::SetBloom(v) => c.sim.bloom = v.clamp(0.0, 1.0),
        SimAction::SetToneMap(v) => c.sim.tone_map = v,
        SimAction::SetCanvasStyle(style) => {
            if c.sim.canvas_style != style {
                c.sim.canvas_style = style;
                c.ui.show_toast(format!("Canvas style: {}", style.label()));
            }
        }
        SimAction::SetLicStrength(v) => c.sim.lic_strength = v.clamp(0.0, 1.0),
        SimAction::SetLicAllViews(v) => c.sim.lic_all_views = v,
        SimAction::SetPivEnabled(v) => c.sim.piv_enabled = v,
        SimAction::SetPivCountK(v) => c.sim.piv_count_k = v.clamp(16, 128),
        SimAction::SetPivTrail(v) => c.sim.piv_trail = v.clamp(0.0, 1.0),
        SimAction::SetPivInertia(v) => c.sim.piv_inertia = v.clamp(0.0, 1.0),
        SimAction::SetPivStyle(v) => c.sim.piv_style = v,
        SimAction::SetGiEnabled(v) => c.sim.gi_enabled = v,
        SimAction::SetGiChamberLight(v) => c.sim.gi_chamber_light = v.clamp(0.0, 1.5),
        SimAction::SetGiShadowDepth(v) => c.sim.gi_shadow_depth = v.clamp(0.0, 1.0),
        SimAction::SetGiFireGain(v) => c.sim.gi_fire_gain = v.clamp(0.0, 2.0),
        SimAction::SetApproxTracerSinglePass(v) => c.sim.approx_tracer_single_pass = v,
        SimAction::SetApproxTracerOncePerFrame(v) => c.sim.approx_tracer_once_per_frame = v,
        SimAction::SetApproxHdrHalfRes(v) => c.sim.approx_hdr_half_res = v,
        SimAction::SetApproxVisualF16(v) => c.sim.approx_visual_f16 = v && c.ui.f16_available,
    }
}

fn apply_tool_action(action: ToolAction, c: &mut ActionCtx<'_>) {
    match action {
        ToolAction::SetTracerMode(v) => c.tool.tracer_mode = v,
        ToolAction::SetTracerColor(v) => c.tool.tracer_color = v,
        ToolAction::SetTracerRelease(v) => c.tool.tracer_release = v,
        ToolAction::SetTracerRadiusPx(v) => c.tool.tracer_radius_px = v,
        ToolAction::SetStirStrength(v) => c.tool.stir_strength = v,
        ToolAction::SetStirRadiusPx(v) => c.tool.stir_radius_px = v,
        ToolAction::SetTempPower(v) => c.tool.temp_power = v,
        ToolAction::SetTempRadiusPx(v) => c.tool.temp_radius_px = v,
        ToolAction::SetSolidShape(v) => c.tool.solid_shape = v,
        ToolAction::SetSolidSoftLandingMs(v) => c.tool.solid_soft_landing_ms = v,
        ToolAction::SetBoundaryBrushKind(v) => c.tool.boundary_brush_kind = v,
        ToolAction::SetBoundaryBrushPct(v) => c.tool.boundary_brush_pct = v,
        ToolAction::SetBoundaryBrushMode(v) => {
            c.tool.boundary_brush_mode = if c.sim.solver_mode == SolverMode::Incompressible {
                InflowMode::TotalPressurePlenum
            } else {
                v
            };
        }
        ToolAction::SetBoundaryBrushSpeed(v) => c.tool.boundary_brush_speed = v,
        ToolAction::ApplyEmitterTemplate {
            matter,
            thermal,
            jet,
            mod_mode,
        } => {
            let mod_mode = if c.sim.solver_mode == SolverMode::Incompressible
                && mod_mode == EmitterModMode::Acoustic
            {
                EmitterModMode::Continuous
            } else {
                mod_mode
            };
            c.tool
                .apply_emitter_template(matter, thermal, jet, mod_mode);
        }
        ToolAction::SetEmitterMatter(v) => c.tool.emitter_matter = v,
        ToolAction::SetEmitterColor(v) => c.tool.emitter_color = v,
        ToolAction::SetEmitterMatterRate(v) => c.tool.emitter_matter_rate = v,
        ToolAction::SetEmitterThermal(v) => {
            if c.tool.emitter_mod_mode == crate::fluid::emitter::EmitterModMode::Acoustic {
                c.tool.emitter_mod_mode = crate::fluid::emitter::EmitterModMode::Continuous;
            }
            c.tool.emitter_thermal = v;
        }
        ToolAction::SetEmitterHeatPower(v) => c.tool.emitter_heat_power = v,
        ToolAction::SetEmitterJetPower(v) => c.tool.emitter_jet_power = v,
        ToolAction::SetEmitterRadiusPx(v) => c.tool.emitter_radius_px = v,
        ToolAction::SetEmitterModMode(v) => {
            let v = if c.sim.solver_mode == SolverMode::Incompressible
                && v == EmitterModMode::Acoustic
            {
                EmitterModMode::Continuous
            } else {
                v
            };
            c.tool.emitter_mod_mode = v;
            if v == EmitterModMode::Acoustic && c.tool.emitter_heat_power < 0.2 {
                c.tool.emitter_heat_power = 1.5;
            }
        }
        ToolAction::SetEmitterModFreq(v) => c.tool.emitter_mod_freq = v,
        ToolAction::SetEmitterModPhaseDeg(v) => c.tool.emitter_mod_phase_deg = v,
        ToolAction::SetEmitterModDuty(v) => c.tool.emitter_mod_duty = v,
    }
}

fn apply_scene_action(action: SceneAction, c: &mut ActionCtx<'_>) {
    match action {
        SceneAction::SetSolidRadius { idx, radius } => c.scene.shapes[idx].set_radius(radius),
        SceneAction::SetSolidHalfExtents {
            idx,
            half_w,
            half_h,
        } => c.scene.shapes[idx].set_half_extents(half_w, half_h),
        SceneAction::SetSolidAngleDeg { idx, angle_deg } => {
            c.scene.shapes[idx].set_angle_deg(angle_deg);
        }
        SceneAction::SetSolidMotion { idx, motion } => {
            if let Some(s) = c.scene.shapes.get_mut(idx) {
                s.set_motion(motion);
            }
        }
        SceneAction::SetSolidDensity { idx, density_ratio } => {
            if let Some(s) = c.scene.shapes.get_mut(idx) {
                s.set_density_ratio(density_ratio);
            }
        }
        SceneAction::DeleteSolid(idx) => {
            c.scene.remove_solid(idx);
        }
        SceneAction::SetBoundarySpan {
            idx,
            pos_pct,
            width_pct,
        } => {
            let next = c.scene.boundary.update_port_span(idx, pos_pct, width_pct);
            c.scene.selection = next.map(Selection::Boundary);
        }
        SceneAction::SetBoundaryInflowMode { idx, mode } => {
            let mode = if c.sim.solver_mode == SolverMode::Incompressible {
                InflowMode::TotalPressurePlenum
            } else {
                mode
            };
            c.scene.boundary.set_port_inflow_mode(idx, mode);
            c.tool.boundary_brush_mode = mode;
        }
        SceneAction::SetBoundarySpeed { idx, speed } => {
            c.scene.boundary.set_port_speed(idx, speed);
            c.tool.boundary_brush_speed = speed;
            if c.scene.boundary.ports[idx].kind == BoundaryKind::Inflow {
                c.tool.boundary_brush_mode = c.scene.boundary.ports[idx].inflow_mode;
            }
        }
        SceneAction::ToggleBoundaryKind(idx) => {
            let next = c
                .scene
                .boundary
                .toggle_port_kind(idx, c.tool.boundary_brush_speed);
            c.scene.selection = next.map(Selection::Boundary);
            if let Some(next_idx) = next {
                let port = c.scene.boundary.ports[next_idx];
                if port.kind == BoundaryKind::Inflow {
                    c.tool.boundary_brush_speed = port.speed;
                    c.tool.boundary_brush_mode = port.inflow_mode;
                }
            }
        }
        SceneAction::DeleteBoundary(idx) => {
            c.scene.remove_boundary(idx);
        }
        SceneAction::ResetBoundaryPorts => {
            c.scene.reset_boundaries();
        }
        SceneAction::ApplyWindTunnelBoundary => {
            c.scene.boundary = BoundaryConfig::wind_tunnel_mode(
                c.tool.boundary_brush_speed,
                c.tool.boundary_brush_mode,
            );
            c.scene.normalize_for_mode(c.sim.solver_mode);
            c.scene.selection = Some(Selection::Boundary(0));
        }
        SceneAction::ApplyOpenTopBoundary => {
            c.scene.boundary = BoundaryConfig::open_top();
            c.scene.selection = Some(Selection::Boundary(0));
        }
        SceneAction::SetEmitterMatter { idx, matter } => {
            c.scene.emitters[idx].set_matter(matter, 0.80);
        }
        SceneAction::SetEmitterColor { idx, color, oklab } => {
            c.scene.emitters[idx].set_rainbow(color.rainbow);
            c.scene.emitters[idx].set_color_oklab(oklab);
        }
        SceneAction::SetEmitterMatterRate { idx, rate } => {
            c.scene.emitters[idx].set_matter_rate(rate);
        }
        SceneAction::SetEmitterThermalMode { idx, mode } => {
            let cur_mag = c.scene.emitters[idx].signed_heat().abs().max(1.0);
            let next = match mode {
                crate::fluid::emitter::ThermalMode::Off => 0.0,
                crate::fluid::emitter::ThermalMode::Heat => cur_mag,
                crate::fluid::emitter::ThermalMode::Cool => -cur_mag,
            };
            if c.scene.emitters[idx].is_acoustic() {
                c.scene.emitters[idx]
                    .set_mod_mode(crate::fluid::emitter::EmitterModMode::Continuous);
            }
            c.scene.emitters[idx].set_signed_heat(next);
        }
        SceneAction::SetEmitterSignedHeat { idx, signed_heat } => {
            c.scene.emitters[idx].set_signed_heat(signed_heat);
        }
        SceneAction::SetEmitterModMode { idx, mode } => {
            let mode = if c.sim.solver_mode == SolverMode::Incompressible
                && mode == EmitterModMode::Acoustic
            {
                EmitterModMode::Continuous
            } else {
                mode
            };
            c.scene.emitters[idx].set_mod_mode(mode);
            if mode == EmitterModMode::Acoustic && c.scene.emitters[idx].signed_heat().abs() <= 1e-4
            {
                c.scene.emitters[idx].set_signed_heat(1.25);
            }
            c.scene.emitters[idx].arm_one_shot(*c.sim_time);
        }
        SceneAction::SetEmitterModFreq { idx, freq } => {
            c.scene.emitters[idx].set_mod_freq(freq);
        }
        SceneAction::SetEmitterModPhaseDeg { idx, phase_deg } => {
            c.scene.emitters[idx].set_mod_phase_deg(phase_deg);
        }
        SceneAction::SetEmitterModDuty { idx, duty } => {
            c.scene.emitters[idx].set_mod_duty(duty);
        }
        SceneAction::SetEmitterJetPower { idx, jet } => {
            c.scene.emitters[idx].set_jet_power(jet);
        }
        SceneAction::SetEmitterAngleDeg { idx, angle_deg } => {
            c.scene.emitters[idx].set_angle_deg(angle_deg);
        }
        SceneAction::SetEmitterRadiusUv { idx, radius_uv } => {
            c.scene.emitters[idx].set_radius_uv(radius_uv);
        }
        SceneAction::DeleteEmitter(idx) => {
            c.scene.remove_emitter(idx);
        }
    }
}

pub fn apply_ui_action(action: UiAction, c: &mut ActionCtx<'_>) -> bool {
    let mut theme_changed = false;
    match action {
        UiAction::SwapDiagSlot(slot) => c.views.swap_with_main(slot),
        UiAction::RestoreTracer => c.views.restore_tracer(),
        UiAction::ClearAllFields => {
            c.pending.tracer = true;
            c.pending.flow = true;
            c.pending.temperature = true;
            c.ui.show_toast("Reset all fields · obstacles & vents kept");
        }
        UiAction::ClearTracer => c.pending.tracer = true,
        UiAction::ClearFlow => {
            c.pending.flow = true;
            let active_drivers = c.sim.solver_mode == SolverMode::Incompressible
                && (c.sim.buoyancy > 0.05
                    || c.scene.boundary.has_inflow()
                    || !c.scene.emitters.is_empty());
            if active_drivers {
                c.ui.show_toast(
                    "Flow zeroed · active heat/jets keep driving (F resets all fields)",
                );
            } else {
                c.ui.show_toast("Reset flow & pressure");
            }
        }
        UiAction::ClearTemperature => c.pending.temperature = true,
        UiAction::ClearSolids => c.pending.solids = true,
        UiAction::ResetBoundaries => c.pending.boundaries = true,
        UiAction::ClearEmitters => c.pending.emitters = true,
        UiAction::ResetCurrentScene => {
            let recipe = c.projects.active.clone();
            let msg = format!("Reset \"{}\"", recipe.title);
            queue_recipe(c, recipe, msg);
        }
        UiAction::TogglePause => c.sim.paused = !c.sim.paused,
        UiAction::SetColorScheme(scheme) => {
            if c.ui.color_scheme != scheme {
                c.ui.color_scheme = scheme;
                theme_changed = true;
            }
        }
        UiAction::ToggleLeftPane => c.ui.left_open = !c.ui.left_open,
        UiAction::ToggleRightPane => c.ui.right_open = !c.ui.right_open,
        UiAction::SetRightTab(tab) => {
            c.ui.right_open = true;
            c.ui.right_tab = tab;
        }
        UiAction::TogglePhysicsTab => {
            if c.ui.right_open && c.ui.right_tab == RightTab::Physics {
                c.ui.right_tab = RightTab::Lenses;
            } else {
                c.ui.right_open = true;
                c.ui.right_tab = RightTab::Physics;
            }
        }
        UiAction::TogglePresetsMenu => {
            let open = !c.ui.presets_open;
            c.ui.close_popovers();
            c.ui.presets_open = open;
            if open {
                c.projects.refresh_saved();
                notify_project_load_errors(c);
            }
        }
        UiAction::ToggleRegimeMenu => {
            let open = !c.ui.regime_menu_open;
            c.ui.close_popovers();
            c.ui.regime_menu_open = open;
        }
        UiAction::SetSolverMode(mode) => {
            c.ui.close_popovers();
            if c.sim.solver_mode != mode {
                c.sim.solver_mode = mode;
                c.scene.normalize_for_mode(mode);
                normalize_tool_for_solver_mode(c.tool, mode);
                c.projects.active.solver_mode = mode;
                c.projects.active.boundary = c.scene.boundary.clone();
                for emitter in &mut c.projects.active.emitters {
                    emitter.normalize_for_solver_mode(mode);
                }
                let msg = match mode {
                    SolverMode::Compressible => {
                        "Switched to Supersonic Euler · Obstacles & boundaries kept"
                    }
                    SolverMode::Incompressible => {
                        "Switched to Low-Mach · Obstacles & boundaries kept"
                    }
                };
                c.ui.show_toast(msg);
            }
        }
        UiAction::ToggleClearMenu => {
            let open = !c.ui.clear_menu_open;
            c.ui.close_popovers();
            c.ui.clear_menu_open = open;
        }
        UiAction::ClosePopovers => c.ui.close_popovers(),
        UiAction::ToggleNote => c.ui.note_open = !c.ui.note_open,
        UiAction::ToggleCleanView => {
            c.ui.clean_view = !c.ui.clean_view;
            c.canvas_input.clean_view = c.ui.clean_view;
            c.ui.show_toast(if c.ui.clean_view {
                "Clean viewport — overlays hidden (O)"
            } else {
                "Viewport overlays restored (O)"
            });
        }
        UiAction::ToggleApproxSection => c.ui.approx_open = !c.ui.approx_open,
        UiAction::LoadPreset(id) => {
            let recipe = c.projects.select_builtin(id);
            let tag = if recipe.solver_mode == SolverMode::Compressible {
                "Supersonic Euler"
            } else {
                "Low-Mach"
            };
            let msg = format!("Loaded \"{}\" · {tag}", recipe.title);
            queue_recipe(c, recipe, msg);
        }
        UiAction::LoadSavedProject(idx) => {
            if let Some(recipe) = c.projects.select_saved(idx) {
                let msg = format!("Loaded \"{}\"", recipe.title);
                queue_recipe(c, recipe, msg);
            }
        }
        UiAction::DeleteSavedProject(idx) => match c.projects.delete_saved(idx) {
            Ok(()) => c.ui.show_toast("Deleted saved project"),
            Err(e) => c.ui.show_toast(e),
        },
        UiAction::NewBlankProject(mode) => {
            let recipe = c.projects.select_blank(mode);
            let msg = format!("New project: {}", recipe.title);
            queue_recipe(c, recipe, msg);
        }
        UiAction::OpenSavePrompt => {
            c.ui.close_popovers();
            c.projects.refresh_saved();
            notify_project_load_errors(c);
            c.ui.presets_open = true;
            c.ui.save_prompt_open = true;
            c.ui.save_prompt_focus_pending = true;
            c.ui.save_name_buf = if c.projects.active_preset.is_some() {
                format!("{} Custom", c.projects.active.title)
            } else {
                c.projects.active.title.clone()
            };
        }
        UiAction::SaveProjectAs(raw_name) => {
            let trimmed = raw_name.trim();
            let title = if trimmed.is_empty() {
                if c.projects.active_preset.is_some() {
                    format!("{} Custom", c.projects.active.title)
                } else {
                    c.projects.active.title.clone()
                }
            } else {
                trimmed.to_owned()
            };
            let recipe = ProjectRecipe::capture_from(
                &c.projects.active,
                title.clone(),
                c.sim,
                c.views,
                c.scene,
                !c.sim.canvas_style.is_light(),
            );
            match c.projects.save_recipe(recipe) {
                Ok(_) => c.ui.show_toast(format!("Saved \"{title}\"")),
                Err(e) => c.ui.show_toast(e),
            }
            c.ui.save_prompt_open = false;
            c.ui.save_prompt_focus_pending = false;
        }
        UiAction::Undo => {
            if c.history.undo(c.scene) {
                c.scene.normalize_for_mode(c.sim.solver_mode);
                c.history.replace_current(c.scene);
                normalize_tool_for_solver_mode(c.tool, c.sim.solver_mode);
                c.canvas_input.cancel_interaction();
                c.ui.show_toast("Undid scene edit");
            }
        }
        UiAction::Redo => {
            if c.history.redo(c.scene) {
                c.scene.normalize_for_mode(c.sim.solver_mode);
                c.history.replace_current(c.scene);
                normalize_tool_for_solver_mode(c.tool, c.sim.solver_mode);
                c.canvas_input.cancel_interaction();
                c.ui.show_toast("Redid scene edit");
            }
        }
        UiAction::CopySelection => {
            if let Some(item) = c.scene.copy_selected() {
                let lbl = item.label();
                *c.clipboard = Some(item);
                *c.last_paste_uv = None;
                *c.paste_cascade = 0;
                c.ui.show_toast(format!("Copied {lbl} (Ctrl+V to paste)"));
            } else if matches!(c.scene.selection, Some(Selection::Boundary(_))) {
                c.ui.show_toast("Boundary vents cannot be copied");
            }
        }
        UiAction::PasteClipboard => {
            if let Some(item) = *c.clipboard {
                let pointer = c.canvas_input.pointer_uv;
                let target_uv = match pointer {
                    Some(p) => {
                        let same = c.last_paste_uv.is_some_and(|prev| {
                            (prev[0] - p[0]).abs() < 1e-5 && (prev[1] - p[1]).abs() < 1e-5
                        });
                        *c.last_paste_uv = Some(p);
                        if same {
                            *c.paste_cascade = c.paste_cascade.saturating_add(1);
                        } else {
                            *c.paste_cascade = 0;
                        }
                        let offset = 0.04 * *c.paste_cascade as f32;
                        Some([(p[0] + offset).min(0.94), (p[1] + offset).min(0.94)])
                    }
                    None => {
                        *c.last_paste_uv = None;
                        *c.paste_cascade = 0;
                        None
                    }
                };
                if let Some(lbl) = c.scene.paste_item(item, target_uv, *c.sim_time) {
                    c.scene.normalize_for_mode(c.sim.solver_mode);
                    // Update stored clipboard position so pointer-less repeated Ctrl+V cascades too.
                    if let Some(updated) = c.scene.copy_selected() {
                        *c.clipboard = Some(updated);
                    }
                    keep_selection_with_active_tool(c);
                    c.history.commit_if_changed(c.scene);
                    c.ui.show_toast(format!("Pasted {lbl}"));
                } else if let Some(msg) = c.scene.notice.take() {
                    c.ui.show_toast(msg);
                }
            }
        }
        UiAction::DuplicateSelection => {
            if let Some(item) = c.scene.copy_selected() {
                if let Some(lbl) = c.scene.paste_item(item, None, *c.sim_time) {
                    c.scene.normalize_for_mode(c.sim.solver_mode);
                    keep_selection_with_active_tool(c);
                    c.history.commit_if_changed(c.scene);
                    c.ui.show_toast(format!("Duplicated {lbl}"));
                } else if let Some(msg) = c.scene.notice.take() {
                    c.ui.show_toast(msg);
                }
            } else if matches!(c.scene.selection, Some(Selection::Boundary(_))) {
                c.ui.show_toast("Boundary vents cannot be duplicated");
            }
        }
        UiAction::ClearSelection => {
            c.scene.selection = None;
            c.canvas_input.cancel_interaction();
        }
        UiAction::SelectTool(kind) => select_tool(c, kind),
        UiAction::CloseSavePrompt => {
            c.ui.save_prompt_open = false;
            c.ui.save_prompt_focus_pending = false;
        }
        UiAction::Sim(a) => apply_sim_action(a, c),
        UiAction::Tool(a) => apply_tool_action(a, c),
        UiAction::Scene(a) => {
            *c.scene_edit_pending = true;
            apply_scene_action(a, c);
        }
    }
    theme_changed
}

pub fn handle_key_code(code: KeyCode, mods: ModifiersState, c: &mut ActionCtx<'_>) {
    if mods.control_key() || mods.super_key() {
        match code {
            KeyCode::KeyZ if mods.shift_key() => {
                let _ = apply_ui_action(UiAction::Redo, c);
                return;
            }
            KeyCode::KeyZ => {
                let _ = apply_ui_action(UiAction::Undo, c);
                return;
            }
            KeyCode::KeyY => {
                let _ = apply_ui_action(UiAction::Redo, c);
                return;
            }
            KeyCode::KeyS => {
                let _ = apply_ui_action(UiAction::OpenSavePrompt, c);
                return;
            }
            KeyCode::KeyC => {
                let _ = apply_ui_action(UiAction::CopySelection, c);
                return;
            }
            KeyCode::KeyV => {
                let _ = apply_ui_action(UiAction::PasteClipboard, c);
                return;
            }
            KeyCode::KeyD => {
                let _ = apply_ui_action(UiAction::DuplicateSelection, c);
                return;
            }
            _ => {}
        }
    }

    match code {
        KeyCode::Space => c.sim.paused = !c.sim.paused,
        KeyCode::KeyS => select_tool(c, ToolKind::Select),
        KeyCode::Digit1 => select_tool(c, ToolKind::Tracer),
        KeyCode::Digit2 => select_tool(c, ToolKind::Stir),
        KeyCode::Digit3 => select_tool(c, ToolKind::Temperature),
        KeyCode::Digit4 => select_tool(c, ToolKind::Solid),
        KeyCode::Digit5 => select_tool(c, ToolKind::Boundary),
        KeyCode::Digit6 => select_tool(c, ToolKind::Emitter),
        KeyCode::Digit0 => c.views.restore_tracer(),
        KeyCode::KeyF => {
            let _ = apply_ui_action(UiAction::ClearAllFields, c);
        }
        KeyCode::KeyC => c.pending.tracer = true,
        KeyCode::KeyV => {
            let _ = apply_ui_action(UiAction::ClearFlow, c);
        }
        KeyCode::KeyH => {
            c.pending.temperature = true;
            let msg = if c.sim.solver_mode == SolverMode::Compressible {
                "Reset flow & ambient (H)"
            } else {
                "Clear temperature (H)"
            };
            c.ui.show_toast(msg);
        }
        KeyCode::KeyX => c.pending.solids = true,
        KeyCode::KeyB => c.pending.boundaries = true,
        KeyCode::KeyE => c.pending.emitters = true,
        KeyCode::BracketLeft | KeyCode::KeyM => c.ui.left_open = !c.ui.left_open,
        KeyCode::Tab => c.ui.right_open = !c.ui.right_open,
        KeyCode::Delete | KeyCode::Backspace => {
            c.canvas_input.cancel_interaction();
            c.scene.delete_selected_for_tool(c.tool.active);
        }
        KeyCode::KeyT => {
            let _ = apply_ui_action(UiAction::TogglePhysicsTab, c);
        }
        KeyCode::KeyO => {
            let _ = apply_ui_action(UiAction::ToggleCleanView, c);
        }
        KeyCode::KeyP => {
            let _ = apply_ui_action(UiAction::TogglePresetsMenu, c);
        }
        KeyCode::KeyR => {
            let _ = apply_ui_action(UiAction::ResetCurrentScene, c);
        }
        KeyCode::Escape => {
            if c.ui.any_popover_open() {
                c.ui.close_popovers();
            } else {
                c.scene.selection = None;
                c.canvas_input.cancel_interaction();
                c.scene.clear_solid_velocities();
                *c.prev_sim_uv = None;
            }
        }
        _ => {}
    }
}

#[derive(Debug, Default, Clone)]
pub struct PendingClears {
    pub tracer: bool,
    pub flow: bool,
    pub temperature: bool,
    pub solids: bool,
    pub boundaries: bool,
    pub emitters: bool,
    pub reset_all: bool,
}

impl PendingClears {
    pub fn apply(
        &mut self,
        fluid: &mut GpuFluid,
        scene: &mut SceneObjects,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if self.reset_all {
            scene.clear_all();
            fluid.boundary = scene.boundary.clone();
            fluid.reset(encoder);
            fluid.schedule_stats_copy(encoder);
            *self = Self::default();
            return;
        }
        let mut any = false;
        if self.tracer {
            fluid.clear_tracer(encoder);
            self.tracer = false;
            any = true;
        }
        if self.flow {
            fluid.clear_flow(encoder);
            self.flow = false;
            any = true;
        }
        if self.temperature {
            fluid.clear_temperature(encoder);
            self.temperature = false;
            any = true;
        }
        if self.solids {
            scene.clear_solids();
            fluid.clear_solids(encoder);
            self.solids = false;
            any = true;
        }
        if self.boundaries {
            scene.reset_boundaries();
            fluid.boundary = scene.boundary.clone();
            self.boundaries = false;
        }
        if self.emitters {
            scene.clear_emitters();
            self.emitters = false;
        }
        if any {
            fluid.encode_reduce(encoder);
            fluid.schedule_stats_copy(encoder);
        }
    }
}

#[cfg(test)]
mod tests;
