use winit::keyboard::ModifiersState;

use crate::config::{SimConfig, ViewLayoutState};
use crate::history::UndoHistory;
use crate::input::{ActionCtx, CanvasInputState, PendingClears};
use crate::project::{ProjectRecipe, ProjectStore};
use crate::scene::{ClipboardItem, SceneObjects};
use crate::tool::ToolState;
use crate::ui::state::UiState;

/// Pure non-GPU application session state (kept separate from `app.rs` window/render orchestration).
pub struct AppSession {
    pub sim: SimConfig,
    pub views: ViewLayoutState,
    pub tool: ToolState,
    pub scene: SceneObjects,
    pub clipboard: Option<ClipboardItem>,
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

impl Default for AppSession {
    fn default() -> Self {
        let projects = ProjectStore::default();
        let active = &projects.active;
        let sim = SimConfig {
            solver_mode: active.solver_mode,
            buoyancy: active.buoyancy,
            vorticity: active.vorticity,
            temp_relax: active.temp_relax,
            viscosity: active.viscosity,
            ..Default::default()
        };
        let mut views = ViewLayoutState::default();
        if views.main != active.default_view {
            if let Some(slot) = views
                .diag_slots
                .iter()
                .position(|&v| v == active.default_view)
            {
                views.swap_with_main(slot);
            } else {
                views.main = active.default_view;
            }
        }
        let scene = SceneObjects {
            boundary: active.boundary.clone(),
            shapes: active.shapes.clone(),
            emitters: active.emitters.clone(),
            ..Default::default()
        };
        Self {
            sim,
            views,
            tool: ToolState::default(),
            scene,
            clipboard: None,
            ui: UiState::default(),
            projects,
            history: UndoHistory::default(),
            canvas_input: CanvasInputState::default(),
            prev_sim_uv: None,
            pending: PendingClears::default(),
            pending_recipe: None,
            modifiers: ModifiersState::default(),
            pointer_over_ui: false,
            sim_time: 0.0,
        }
    }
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
            clipboard: &mut self.clipboard,
            ui: &mut self.ui,
            projects: &mut self.projects,
            history: &mut self.history,
            canvas_input: &mut self.canvas_input,
            prev_sim_uv: &mut self.prev_sim_uv,
            pending: &mut self.pending,
            pending_recipe: &mut self.pending_recipe,
        }
    }

    /// Resyncs the active preset highlight after actions unless a recipe is about to be applied.
    pub fn sync_project_after_actions(&mut self) {
        if self.pending_recipe.is_none() {
            self.projects
                .sync_active_highlight(&self.sim, &self.views, &self.scene);
        }
    }

    /// Applies one frame's queued UI actions immediately; returns whether the theme changed.
    pub fn apply_actions(&mut self, actions: Vec<crate::ui::UiAction>) -> bool {
        let mut theme_changed = false;
        for action in actions {
            theme_changed |= crate::actions::apply_ui_action(action, &mut self.action_ctx());
        }
        theme_changed
    }
}
