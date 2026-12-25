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
    pub last_paste_uv: Option<[f32; 2]>,
    pub paste_cascade: u32,
    pub scene_edit_pending: bool,
    pub modifiers: ModifiersState,
    pub pointer_over_ui: bool,
    pub ui_pointer_active: bool,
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
            last_paste_uv: None,
            paste_cascade: 0,
            scene_edit_pending: false,
            modifiers: ModifiersState::default(),
            pointer_over_ui: false,
            ui_pointer_active: false,
            sim_time: 0.0,
        }
    }
}

impl AppSession {
    /// Commits scene edits only outside canvas/UI pointer gestures so slider drags coalesce into one undo step.
    pub fn commit_scene_if_idle(&mut self) -> bool {
        if self.canvas_input.is_dragging() || self.ui_pointer_active {
            return false;
        }
        let committed = self.history.commit_if_changed(&self.scene);
        self.scene_edit_pending = false;
        committed
    }

    pub fn on_focus_lost(&mut self) {
        self.modifiers = ModifiersState::empty();
        self.cancel_pointer_interaction();
    }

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
            last_paste_uv: &mut self.last_paste_uv,
            paste_cascade: &mut self.paste_cascade,
            scene_edit_pending: &mut self.scene_edit_pending,
            sim_time: &mut self.sim_time,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fluid::solid::ShapeGpu;

    #[test]
    fn focus_loss_clears_stuck_modifiers_and_pointer_interaction() {
        let mut session = AppSession {
            modifiers: ModifiersState::CONTROL,
            ..Default::default()
        };
        session.canvas_input.lmb_down = true;
        session.canvas_input.pointer_pt = Some([10.0, 20.0]);
        session.canvas_input.pointer_uv = Some([0.4, 0.5]);
        session.prev_sim_uv = Some([0.4, 0.5]);

        session.on_focus_lost();

        assert!(session.modifiers.is_empty());
        assert!(!session.canvas_input.lmb_down);
        assert_eq!(session.canvas_input.pointer_pt, None);
        assert_eq!(session.canvas_input.pointer_uv, None);
        assert_eq!(session.prev_sim_uv, None);
    }

    #[test]
    fn slider_pointer_gesture_coalesces_scene_edits_into_one_undo_step() {
        let mut session = AppSession::default();
        session.scene.shapes.push(ShapeGpu::circle(0.4, 0.5, 0.05));
        session.scene.selection = Some(crate::scene::Selection::Solid(0));
        session.history.reset_to(&session.scene);

        session.ui_pointer_active = true;
        for step in 1..=6 {
            session.scene.shapes[0].set_radius(0.05 + 0.005 * step as f32);
            assert!(
                !session.commit_scene_if_idle(),
                "active slider gesture must not push per-frame undo snapshots"
            );
        }
        session.ui_pointer_active = false;
        assert!(session.commit_scene_if_idle());
        assert!(!session.commit_scene_if_idle());
        assert!(session.history.undo(&mut session.scene));
        assert!((session.scene.shapes[0].geom[2] - 0.05).abs() < 1e-6);
        assert!(session.history.redo(&mut session.scene));
        assert!((session.scene.shapes[0].geom[2] - 0.08).abs() < 1e-6);
    }

    #[test]
    fn slider_pointer_release_commits_final_value_once() {
        let mut session = AppSession::default();
        session.scene.shapes.push(ShapeGpu::circle(0.4, 0.5, 0.05));
        session.history.reset_to(&session.scene);
        session.ui_pointer_active = true;
        session.scene.shapes[0].set_radius(0.07);
        assert!(!session.commit_scene_if_idle());
        session.ui_pointer_active = false;
        assert!(session.commit_scene_if_idle());
        assert!(!session.commit_scene_if_idle());
    }

    #[test]
    fn pending_dynamic_angle_slider_edit_survives_until_pointer_release() {
        let mut session = AppSession::default();
        let mut body = ShapeGpu::rect_rotated(0.5, 0.5, 0.12, 0.02, 0.0);
        body.set_motion(crate::fluid::solid::SolidMotion::Pinned);
        session.scene.shapes.push(body);
        session.scene.selection = Some(crate::scene::Selection::Solid(0));
        session.history.reset_to(&session.scene);

        session.ui_pointer_active = true;
        crate::actions::apply_ui_action(
            crate::ui::UiAction::Scene(crate::ui::state::SceneAction::SetSolidAngleDeg {
                idx: 0,
                angle_deg: 45.0,
            }),
            &mut session.action_ctx(),
        );
        assert!(session.scene_edit_pending);
        assert!(!session.commit_scene_if_idle());
        // Sync must be skipped while the edit is pending; otherwise the angle edit is swallowed.
        assert!(session.scene_edit_pending);

        session.ui_pointer_active = false;
        assert!(session.commit_scene_if_idle());
        assert!(!session.scene_edit_pending);
        assert!(session.history.undo(&mut session.scene));
        assert!(session.scene.shapes[0].angle_deg().abs() < 1e-4);
    }
}
