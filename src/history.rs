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
        // Strip only transient selection flags; rigid-body velocity/omega are undo state.
        let shapes = scene
            .shapes
            .iter()
            .map(|&s| {
                let mut clean = s;
                clean.meta[1] &= !1u32;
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
    /// Skips synchronization when any non-dynamic scene field differs so pending edits stay undoable.
    pub fn sync_dynamic_poses(&mut self, scene: &SceneObjects) {
        let Some(cur) = self.stack.get_mut(self.cursor) else {
            return;
        };
        if cur.boundary != scene.boundary
            || cur.shapes.len() != scene.shapes.len()
            || cur.emitters.len() != scene.emitters.len()
        {
            return;
        }
        for (snap_s, live_s) in cur.shapes.iter().zip(&scene.shapes) {
            if snap_s.configuration_key() != live_s.configuration_key() {
                return;
            }
        }
        for (snap_e, live_e) in cur.emitters.iter().zip(&scene.emitters) {
            if *snap_e != live_e.stable_snapshot() {
                return;
            }
        }
        for (snap_s, live_s) in cur.shapes.iter_mut().zip(&scene.shapes) {
            if live_s.is_dynamic() && snap_s.motion() == live_s.motion() {
                snap_s.geom[0] = live_s.geom[0];
                snap_s.geom[1] = live_s.geom[1];
                snap_s.xform = live_s.xform;
                snap_s.meta[2] = live_s.meta[2];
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
    fn undo_redo_preserves_rigid_body_linear_and_angular_velocity() {
        let mut body = ShapeGpu::circle(0.3, 0.5, 0.04);
        body.set_motion(crate::fluid::solid::SolidMotion::Free);
        body.set_velocity([1.2, -0.4]);
        body.set_omega(2.5);
        let mut scene = SceneObjects {
            shapes: vec![body],
            ..Default::default()
        };
        let mut hist = UndoHistory::default();
        hist.reset_to(&scene);

        for _ in 0..4 {
            scene.shapes[0].set_center([0.32, 0.49]);
            scene.shapes[0].set_velocity([1.1, -0.3]);
            scene.shapes[0].set_omega(2.0);
            hist.sync_dynamic_poses(&scene);
            assert!(!hist.commit_if_changed(&scene));
        }
        let pre_edit_v = scene.shapes[0].velocity();
        let pre_edit_w = scene.shapes[0].omega();

        scene.shapes[0].set_radius(0.07);
        assert!(hist.commit_if_changed(&scene));
        assert!(hist.undo(&mut scene));
        assert!((scene.shapes[0].geom[2] - 0.04).abs() < 1e-6);
        assert_eq!(scene.shapes[0].velocity(), pre_edit_v);
        assert!((scene.shapes[0].omega() - pre_edit_w).abs() < 1e-6);
        assert!(hist.redo(&mut scene));
        assert!((scene.shapes[0].geom[2] - 0.07).abs() < 1e-6);
        assert_eq!(scene.shapes[0].velocity(), pre_edit_v);
        assert!((scene.shapes[0].omega() - pre_edit_w).abs() < 1e-6);
    }

    #[test]
    fn dynamic_pose_edit_commits_before_sync_and_undo_restores_it() {
        let mut body = ShapeGpu::rect_rotated(0.5, 0.5, 0.12, 0.02, 10.0_f32.to_radians());
        body.set_motion(crate::fluid::solid::SolidMotion::Pinned);
        body.set_omega(2.0);
        let mut scene = SceneObjects {
            shapes: vec![body],
            ..Default::default()
        };
        let mut hist = UndoHistory::default();
        hist.reset_to(&scene);

        scene.shapes[0].set_angle_deg(35.0);
        assert!(hist.commit_if_changed(&scene));
        scene.shapes[0].set_angle_deg(40.0);
        scene.shapes[0].set_omega(2.2);
        hist.sync_dynamic_poses(&scene);
        assert!(!hist.commit_if_changed(&scene));
        assert!(hist.undo(&mut scene));
        assert!((scene.shapes[0].angle_deg() - 10.0).abs() < 1e-4);
        assert!((scene.shapes[0].omega() - 2.0).abs() < 1e-6);
    }

    #[test]
    fn sync_dynamic_poses_skips_when_non_dynamic_scene_field_differs() {
        let mut body = ShapeGpu::circle(0.4, 0.5, 0.05);
        body.set_motion(crate::fluid::solid::SolidMotion::Free);
        body.set_velocity([1.0, 0.0]);
        let mut scene = SceneObjects {
            shapes: vec![body],
            ..Default::default()
        };
        let mut hist = UndoHistory::default();
        hist.reset_to(&scene);
        let initial_center = hist.stack[0].shapes[0].center();

        scene.boundary = crate::fluid::boundary::BoundaryConfig::wind_tunnel(0.8);
        scene.shapes[0].set_center([0.46, 0.5]);
        scene.shapes[0].set_velocity([1.0, 0.0]);
        hist.sync_dynamic_poses(&scene);

        assert_eq!(
            hist.stack[hist.cursor].shapes[0].center(),
            initial_center,
            "sync must skip dynamic pose writeback while an unrelated edit is pending"
        );
        assert!(hist.commit_if_changed(&scene));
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
