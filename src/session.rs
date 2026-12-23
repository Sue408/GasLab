use winit::keyboard::ModifiersState;

use crate::config::{SimConfig, ViewLayoutState};
use crate::history::UndoHistory;
use crate::input::{ActionCtx, CanvasInputState, PendingClears};
use crate::project::{ProjectRecipe, ProjectStore};
use crate::scene::SceneObjects;
use crate::tool::ToolState;
use crate::ui::state::UiState;

/// Pure non-GPU application session state (kept separate from `app.rs` window/render orchestration).
#[derive(Default)]
pub struct AppSession {
    pub sim: SimConfig,
    pub views: ViewLayoutState,
    pub tool: ToolState,
    pub scene: SceneObjects,
    pub ui: UiState,
    pub projects: ProjectStore,
    pub history: UndoHistory,
    pub canvas_input: CanvasInputState,
    pub prev_sim_uv: Option<[f32; 2]>,
    pub pending: PendingClears,
    pub pending_recipe: Option<ProjectRecipe>,
    pub modifiers: ModifiersState,
    pub pointer_over_ui: bool,
    pub sim_time: f32,
}

impl AppSession {
    pub fn cancel_pointer_interaction(&mut self) {
        self.canvas_input.cancel_interaction();
        self.canvas_input.pointer_pt = None;
        self.canvas_input.pointer_uv = None;
        self.prev_sim_uv = None;
        self.pointer_over_ui = false;
        self.scene.clear_solid_velocities();
    }

    pub fn action_ctx(&mut self) -> ActionCtx<'_> {
        ActionCtx {
            sim: &mut self.sim,
            views: &mut self.views,
            tool: &mut self.tool,
            scene: &mut self.scene,
            ui: &mut self.ui,
            projects: &mut self.projects,
            history: &mut self.history,
            canvas_input: &mut self.canvas_input,
            prev_sim_uv: &mut self.prev_sim_uv,
            pending: &mut self.pending,
            pending_recipe: &mut self.pending_recipe,
        }
    }
}
