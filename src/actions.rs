use crate::config::{SimConfig, ViewLayoutState};
use crate::fluid::GpuFluid;
use crate::input::CanvasInputState;
use crate::presets::PresetId;
use crate::scene::SceneObjects;
use crate::tool::{ToolKind, ToolState};
use crate::ui::UiAction;
use winit::keyboard::KeyCode;

#[allow(clippy::too_many_arguments)]
pub fn apply_ui_action(
    action: UiAction,
    sim: &mut SimConfig,
    views: &mut ViewLayoutState,
    tool: &mut ToolState,
    scene: &mut SceneObjects,
    canvas_input: &mut CanvasInputState,
    prev_sim_uv: &mut Option<[f32; 2]>,
    pending: &mut PendingClears,
    pending_preset: &mut Option<PresetId>,
    active_preset: &mut Option<PresetId>,
    tune_open: &mut bool,
    presets_open: &mut bool,
) {
    match action {
        UiAction::SwapDiagSlot(slot) => views.swap_with_main(slot),
        UiAction::RestoreTracer => views.restore_tracer(),
        UiAction::ClearTracer => pending.tracer = true,
        UiAction::ClearFlow => pending.flow = true,
        UiAction::ClearTemperature => pending.temperature = true,
        UiAction::ClearSolids => pending.solids = true,
        UiAction::ResetBoundaries => pending.boundaries = true,
        UiAction::ClearEmitters => pending.emitters = true,
        UiAction::TogglePause => sim.paused = !sim.paused,
        UiAction::TogglePresetsDrawer => {
            *presets_open = !*presets_open;
            if *presets_open {
                *tune_open = false;
            }
        }
        UiAction::ClosePresetsDrawer => *presets_open = false,
        UiAction::LoadPreset(id) => {
            *pending_preset = Some(id);
            *active_preset = Some(id);
            *presets_open = false;
            canvas_input.cancel_interaction();
            *prev_sim_uv = None;
        }
        UiAction::ToggleTuneDrawer => {
            *tune_open = !*tune_open;
            if *tune_open {
                *presets_open = false;
            }
        }
        UiAction::CloseTuneDrawer => *tune_open = false,
        UiAction::ToggleContextCard => tool.context_minimized = !tool.context_minimized,
        UiAction::SelectTool(kind) => {
            tool.active = kind;
            canvas_input.cancel_interaction();
            scene.clear_solid_velocities();
            *prev_sim_uv = None;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn handle_key_code(
    code: KeyCode,
    sim: &mut SimConfig,
    views: &mut ViewLayoutState,
    tool: &mut ToolState,
    scene: &mut SceneObjects,
    canvas_input: &mut CanvasInputState,
    prev_sim_uv: &mut Option<[f32; 2]>,
    pending: &mut PendingClears,
    tune_open: &mut bool,
    presets_open: &mut bool,
) {
    let mut select_tool = |kind: ToolKind| {
        tool.active = kind;
        canvas_input.cancel_interaction();
        scene.clear_solid_velocities();
        *prev_sim_uv = None;
    };
    match code {
        KeyCode::Space => sim.paused = !sim.paused,
        KeyCode::Digit1 => select_tool(ToolKind::Tracer),
        KeyCode::Digit2 => select_tool(ToolKind::Stir),
        KeyCode::Digit3 => select_tool(ToolKind::Temperature),
        KeyCode::Digit4 => select_tool(ToolKind::Solid),
        KeyCode::Digit5 => select_tool(ToolKind::Boundary),
        KeyCode::Digit6 => select_tool(ToolKind::Emitter),
        KeyCode::Digit0 => views.restore_tracer(),
        KeyCode::KeyC => pending.tracer = true,
        KeyCode::KeyV => pending.flow = true,
        KeyCode::KeyH => pending.temperature = true,
        KeyCode::KeyX => pending.solids = true,
        KeyCode::KeyB => pending.boundaries = true,
        KeyCode::KeyE => pending.emitters = true,
        KeyCode::KeyM => tool.context_minimized = !tool.context_minimized,
        KeyCode::Delete | KeyCode::Backspace => {
            canvas_input.cancel_interaction();
            scene.delete_selected();
        }
        KeyCode::KeyT => {
            *tune_open = !*tune_open;
            if *tune_open {
                *presets_open = false;
            }
        }
        KeyCode::KeyP => {
            *presets_open = !*presets_open;
            if *presets_open {
                *tune_open = false;
            }
        }
        KeyCode::KeyR => {
            pending.reset_all = true;
            canvas_input.cancel_interaction();
            *prev_sim_uv = None;
        }
        KeyCode::Escape => {
            if *tune_open || *presets_open {
                *tune_open = false;
                *presets_open = false;
            } else {
                scene.selection = None;
                canvas_input.cancel_interaction();
                scene.clear_solid_velocities();
                *prev_sim_uv = None;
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
