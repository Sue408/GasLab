use winit::keyboard::{KeyCode, ModifiersState};

use crate::config::{SimConfig, SolverMode, ViewLayoutState};
use crate::fluid::GpuFluid;
use crate::history::UndoHistory;
use crate::input::CanvasInputState;
use crate::project::{ProjectRecipe, ProjectStore};
use crate::scene::SceneObjects;
use crate::tool::{ToolKind, ToolState};
use crate::ui::UiAction;
use crate::ui::state::{ChamberOpticalMode, RightTab, UiState};

pub struct ActionCtx<'a> {
    pub sim: &'a mut SimConfig,
    pub views: &'a mut ViewLayoutState,
    pub tool: &'a mut ToolState,
    pub scene: &'a mut SceneObjects,
    pub ui: &'a mut UiState,
    pub projects: &'a mut ProjectStore,
    pub history: &'a mut UndoHistory,
    pub canvas_input: &'a mut CanvasInputState,
    pub prev_sim_uv: &'a mut Option<[f32; 2]>,
    pub pending: &'a mut PendingClears,
    pub pending_recipe: &'a mut Option<ProjectRecipe>,
}

fn queue_recipe(c: &mut ActionCtx<'_>, recipe: ProjectRecipe, toast: String) {
    if recipe.prefers_dark_chamber {
        c.ui.chamber_mode = ChamberOpticalMode::Darkroom;
    }
    c.ui.note_open = true;
    c.ui.close_popovers();
    c.ui.show_toast(toast);
    *c.pending_recipe = Some(recipe);
    c.canvas_input.cancel_interaction();
    *c.prev_sim_uv = None;
}

pub fn apply_ui_action(action: UiAction, c: &mut ActionCtx<'_>) -> bool {
    let mut theme_changed = false;
    match action {
        UiAction::SwapDiagSlot(slot) => c.views.swap_with_main(slot),
        UiAction::RestoreTracer => c.views.restore_tracer(),
        UiAction::ClearTracer => c.pending.tracer = true,
        UiAction::ClearFlow => c.pending.flow = true,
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
        UiAction::SetChamberMode(mode) => {
            if c.ui.chamber_mode != mode {
                c.ui.chamber_mode = mode;
                let label = match mode {
                    ChamberOpticalMode::Darkroom => "Canvas optics: Darkroom (HDR Glow)",
                    ChamberOpticalMode::Daylight => "Canvas optics: Paper (Ink / Schlieren)",
                };
                c.ui.show_toast(label);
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
                c.projects.active.solver_mode = mode;
                if mode == SolverMode::Compressible {
                    if c.tool.tracer_mode == crate::tool::TracerBrushMode::Fuel {
                        c.tool.tracer_mode = crate::tool::TracerBrushMode::Smoke;
                    }
                    if c.tool.emitter_matter == crate::fluid::emitter::MatterKind::Fuel {
                        c.tool.emitter_matter = crate::fluid::emitter::MatterKind::None;
                    }
                } else {
                    // Mach-freestream bin encoding is compressible-only; normalize against incompressible inflows.
                    c.scene.boundary.ports.iter_mut().for_each(|p| {
                        p.inflow_mode = crate::fluid::boundary::InflowMode::TotalPressurePlenum;
                    });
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
            c.ui.presets_open = true;
            c.ui.save_prompt_open = true;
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
                !c.ui.chamber_mode.is_light(),
            );
            match c.projects.save_recipe(recipe) {
                Ok(_) => c.ui.show_toast(format!("Saved \"{title}\"")),
                Err(e) => c.ui.show_toast(e),
            }
            c.ui.save_prompt_open = false;
        }
        UiAction::Undo => {
            if c.history.undo(c.scene) {
                c.canvas_input.cancel_interaction();
                c.ui.show_toast("Undid scene edit");
            }
        }
        UiAction::Redo => {
            if c.history.redo(c.scene) {
                c.canvas_input.cancel_interaction();
                c.ui.show_toast("Redid scene edit");
            }
        }
        UiAction::SelectTool(kind) => {
            c.tool.active = kind;
            c.ui.clear_menu_open = false;
            c.canvas_input.cancel_interaction();
            c.scene.clear_solid_velocities();
            *c.prev_sim_uv = None;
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
            _ => {}
        }
    }

    let mut select_tool = |kind: ToolKind| {
        c.tool.active = kind;
        c.ui.clear_menu_open = false;
        c.canvas_input.cancel_interaction();
        c.scene.clear_solid_velocities();
        *c.prev_sim_uv = None;
    };
    match code {
        KeyCode::Space => c.sim.paused = !c.sim.paused,
        KeyCode::Digit1 => select_tool(ToolKind::Tracer),
        KeyCode::Digit2 => select_tool(ToolKind::Stir),
        KeyCode::Digit3 => select_tool(ToolKind::Temperature),
        KeyCode::Digit4 => select_tool(ToolKind::Solid),
        KeyCode::Digit5 => select_tool(ToolKind::Boundary),
        KeyCode::Digit6 => select_tool(ToolKind::Emitter),
        KeyCode::Digit0 => c.views.restore_tracer(),
        KeyCode::KeyC => c.pending.tracer = true,
        KeyCode::KeyV => c.pending.flow = true,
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
            c.scene.delete_selected();
        }
        KeyCode::KeyT => {
            let _ = apply_ui_action(UiAction::TogglePhysicsTab, c);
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
