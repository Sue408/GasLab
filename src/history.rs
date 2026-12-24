use crate::fluid::boundary::BoundaryConfig;
use crate::fluid::emitter::EmitterGpu;
use crate::fluid::solid::ShapeGpu;
use crate::scene::SceneObjects;

const MAX_UNDO_STEPS: usize = 50;

#[derive(Debug, Clone, PartialEq)]
pub struct SceneSnapshot {
    pub boundary: BoundaryConfig,
    pub shapes: Vec<ShapeGpu>,
    pub emitters: Vec<EmitterGpu>,
}

impl SceneSnapshot {
    pub fn capture(scene: &SceneObjects) -> Self {
        // Strip transient selection flags & drag velocities so pure clicks don't pollute undo history.
        let shapes = scene
            .shapes
            .iter()
            .map(|&s| {
                let mut clean = s;
                clean.xform[2] = 0.0;
                clean.xform[3] = 0.0;
                clean.meta[1] &= !1u32;
                clean.meta[2] = 0;
                clean
            })
            .collect();
        Self {
            boundary: scene.boundary.clone(),
            shapes,
            emitters: scene
                .emitters
                .iter()
                .map(|&e| e.stable_snapshot())
                .collect(),
        }
    }

    pub fn restore_into(&self, scene: &mut SceneObjects) {
        scene.boundary = self.boundary.clone();
        scene.shapes = self.shapes.clone();
        scene.emitters = self.emitters.clone();
        scene.selection = None;
    }
}

#[derive(Debug, Clone)]
pub struct UndoHistory {
    stack: Vec<SceneSnapshot>,
    cursor: usize,
}

impl Default for UndoHistory {
    fn default() -> Self {
        let initial = SceneSnapshot::capture(&SceneObjects::default());
        Self {
            stack: vec![initial],
            cursor: 0,
        }
    }
}

impl UndoHistory {
    pub fn reset_to(&mut self, scene: &SceneObjects) {
        self.stack.clear();
        self.stack.push(SceneSnapshot::capture(scene));
        self.cursor = 0;
    }

    /// Commits a new snapshot if the scene geometry differs from the current cursor.
    pub fn commit_if_changed(&mut self, scene: &SceneObjects) -> bool {
        let snap = SceneSnapshot::capture(scene);
        if self.stack.get(self.cursor) == Some(&snap) {
            return false;
        }
        self.stack.truncate(self.cursor + 1);
        self.stack.push(snap);
        if self.stack.len() > MAX_UNDO_STEPS {
            let overflow = self.stack.len() - MAX_UNDO_STEPS;
            self.stack.drain(0..overflow);
        }
        self.cursor = self.stack.len() - 1;
        true
    }

    pub fn can_undo(&self) -> bool {
        self.cursor > 0
    }

    /// Re-captures the current cursor snapshot after mode normalization so the next frame's
    /// commit check stays equal and redo entries remain intact.
    pub fn replace_current(&mut self, scene: &SceneObjects) {
        if let Some(cur) = self.stack.get_mut(self.cursor) {
            *cur = SceneSnapshot::capture(scene);
        }
    }

    /// Keeps the active undo snapshot synchronized with autonomous dynamic rigid-body motion
    /// so spinning rotors and drifting free bodies do not pollute the Undo stack.
    pub fn sync_dynamic_poses(&mut self, scene: &SceneObjects) {
        let Some(cur) = self.stack.get_mut(self.cursor) else {
            return;
        };
        if cur.shapes.len() != scene.shapes.len() {
            return;
        }
        for (snap_s, live_s) in cur.shapes.iter_mut().zip(&scene.shapes) {
            if live_s.is_dynamic() && snap_s.motion() == live_s.motion() {
                snap_s.geom[0] = live_s.geom[0];
                snap_s.geom[1] = live_s.geom[1];
                snap_s.xform[0] = live_s.xform[0];
                snap_s.xform[1] = live_s.xform[1];
            }
        }
    }

    pub fn can_redo(&self) -> bool {
        self.cursor + 1 < self.stack.len()
    }

    pub fn undo(&mut self, scene: &mut SceneObjects) -> bool {
        if !self.can_undo() {
            return false;
        }
        self.cursor -= 1;
        self.stack[self.cursor].restore_into(scene);
        true
    }

    pub fn redo(&mut self, scene: &mut SceneObjects) -> bool {
        if !self.can_redo() {
            return false;
        }
        self.cursor += 1;
        self.stack[self.cursor].restore_into(scene);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rainbow_emitter_color_animation_does_not_pollute_undo_history() {
        let mut scene = SceneObjects::default();
        let em = EmitterGpu::smoke([0.4, 0.5], 0.04, 0.8, [0.4, 0.5, 0.6]).with_rainbow(true);
        scene.push_emitter(em);
        let mut hist = UndoHistory::default();
        hist.reset_to(&scene);
        let initial_color = scene.emitters[0].color_rgb_u8();
        for frame in 1..=30 {
            scene.tick_rainbow_emitters(frame as f32 * 0.12);
            assert_ne!(
                scene.emitters[0].color_rgb_u8(),
                initial_color,
                "rainbow emitter should animate its live color"
            );
            assert!(
                !hist.commit_if_changed(&scene),
                "rainbow color animation must not push undo snapshots"
            );
        }
        // Real edits still commit and undo cleanly.
        scene.emitters[0].set_radius_uv(0.075);
        assert!(hist.commit_if_changed(&scene));
        assert!(hist.undo(&mut scene));
        assert!(scene.emitters[0].is_rainbow());
    }

    #[test]
    fn undo_redo_tracks_scene_changes_and_ignores_selection_only_clicks() {
        let mut scene = SceneObjects::default();
        let mut hist = UndoHistory::default();
        assert!(!hist.can_undo());

        scene.push_solid(ShapeGpu::circle(0.5, 0.5, 0.08));
        assert!(hist.commit_if_changed(&scene));
        assert!(hist.can_undo());

        // Selection flag change alone must not add a duplicate history entry.
        scene.sync_solid_flags();
        assert!(!hist.commit_if_changed(&scene));

        scene.push_solid(ShapeGpu::circle(0.3, 0.4, 0.05));
        assert!(hist.commit_if_changed(&scene));
        assert_eq!(scene.shapes.len(), 2);

        assert!(hist.undo(&mut scene));
        assert_eq!(scene.shapes.len(), 1);
        assert!(hist.can_redo());

        assert!(hist.redo(&mut scene));
        assert_eq!(scene.shapes.len(), 2);

        assert!(hist.undo(&mut scene));
        assert!(hist.undo(&mut scene));
        assert!(scene.shapes.is_empty());
        assert!(!hist.can_undo());
    }
}
