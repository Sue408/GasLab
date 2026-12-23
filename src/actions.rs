use winit::keyboard::KeyCode;

use crate::config::{SimConfig, ViewLayoutState};
use crate::fluid::GpuFluid;
use crate::input::CanvasInputState;
use crate::presets::PresetId;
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
    pub canvas_input: &'a mut CanvasInputState,
    pub prev_sim_uv: &'a mut Option<[f32; 2]>,
    pub pending: &'a mut PendingClears,
    pub pending_preset: &'a mut Option<PresetId>,
    pub active_preset: &'a mut Option<PresetId>,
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
            if let Some(id) = *c.active_preset {
                *c.pending_preset = Some(id);
            } else {
                c.pending.reset_all = true;
            }
            c.canvas_input.cancel_interaction();
            *c.prev_sim_uv = None;
        }
        UiAction::TogglePause => c.sim.paused = !c.sim.paused,
        UiAction::ToggleTheme => {
            c.ui.theme.toggle();
            c.ui.chamber_mode = ChamberOpticalMode::from_theme(c.ui.theme);
            theme_changed = true;
        }
        UiAction::ToggleChamberMode => c.ui.chamber_mode.toggle(),
        UiAction::ToggleLeftPane => c.ui.left_open = !c.ui.left_open,
        UiAction::ToggleRightPane => c.ui.right_open = !c.ui.right_open,
        UiAction::SetRightTab(tab) => {
            c.ui.right_open = true;
            c.ui.right_tab = tab;
        }
        UiAction::ToggleTuneTab => {
            if c.ui.right_open && c.ui.right_tab == RightTab::Tune {
                c.ui.right_tab = RightTab::Lenses;
            } else {
                c.ui.right_open = true;
                c.ui.right_tab = RightTab::Tune;
            }
        }
        UiAction::TogglePresetsMenu => {
            c.ui.presets_open = !c.ui.presets_open;
            if c.ui.presets_open {
                c.ui.clear_menu_open = false;
            }
        }
        UiAction::ToggleClearMenu => {
            c.ui.clear_menu_open = !c.ui.clear_menu_open;
            if c.ui.clear_menu_open {
                c.ui.presets_open = false;
            }
        }
        UiAction::ClosePopovers => {
            c.ui.presets_open = false;
            c.ui.clear_menu_open = false;
        }
        UiAction::LoadPreset(id) => {
            *c.pending_preset = Some(id);
            *c.active_preset = Some(id);
            c.ui.chamber_mode = if id.prefers_dark_chamber() {
                ChamberOpticalMode::Darkroom
            } else {
                ChamberOpticalMode::from_theme(c.ui.theme)
            };
            c.ui.presets_open = false;
            c.ui.clear_menu_open = false;
            c.canvas_input.cancel_interaction();
            *c.prev_sim_uv = None;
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

pub fn handle_key_code(code: KeyCode, c: &mut ActionCtx<'_>) {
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
        KeyCode::KeyH => c.pending.temperature = true,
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
            if c.ui.right_open && c.ui.right_tab == RightTab::Tune {
                c.ui.right_tab = RightTab::Lenses;
            } else {
                c.ui.right_open = true;
                c.ui.right_tab = RightTab::Tune;
            }
        }
        KeyCode::KeyP => {
            c.ui.presets_open = !c.ui.presets_open;
            if c.ui.presets_open {
                c.ui.clear_menu_open = false;
            }
        }
        KeyCode::KeyR => {
            if let Some(id) = *c.active_preset {
                *c.pending_preset = Some(id);
            } else {
                c.pending.reset_all = true;
            }
            c.canvas_input.cancel_interaction();
            *c.prev_sim_uv = None;
        }
        KeyCode::Escape => {
            if c.ui.presets_open || c.ui.clear_menu_open {
                c.ui.presets_open = false;
                c.ui.clear_menu_open = false;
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
