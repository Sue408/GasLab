use crate::config::SolverMode;
use crate::fluid::boundary::{
    BoundaryConfig, BoundaryEdge, BoundaryKind, BoundaryPort, EdgeHit, InflowMode,
};
use crate::fluid::emitter::{EmitterGpu, MAX_EMITTERS};
use crate::fluid::solid::{MAX_SOLID_SHAPES, ShapeGpu};
use crate::tool::ToolKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Selection {
    Solid(usize),
    Emitter(usize),
    Boundary(usize),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ClipboardItem {
    Solid(ShapeGpu),
    Emitter(EmitterGpu),
}

impl ClipboardItem {
    pub fn label(self) -> &'static str {
        match self {
            Self::Solid(s) => s.label(),
            Self::Emitter(_) => "Emitter",
        }
    }
}

/// Owns all editable scene objects plus the single global selection.
#[derive(Debug, Clone, Default)]
pub struct SceneObjects {
    pub boundary: BoundaryConfig,
    pub shapes: Vec<ShapeGpu>,
    pub emitters: Vec<EmitterGpu>,
    pub selection: Option<Selection>,
    pub notice: Option<String>,
}

impl SceneObjects {
    pub fn selected_solid_idx(&self) -> Option<usize> {
        match self.selection {
            Some(Selection::Solid(i)) if i < self.shapes.len() => Some(i),
            _ => None,
        }
    }

    pub fn selected_emitter_idx(&self) -> Option<usize> {
        match self.selection {
            Some(Selection::Emitter(i)) if i < self.emitters.len() => Some(i),
            _ => None,
        }
    }

    pub fn selected_boundary_idx(&self) -> Option<usize> {
        match self.selection {
            Some(Selection::Boundary(i)) if i < self.boundary.ports.len() => Some(i),
            _ => None,
        }
    }

    pub fn selected_boundary_port(&self) -> Option<(usize, BoundaryPort)> {
        let idx = self.selected_boundary_idx()?;
        Some((idx, self.boundary.ports[idx]))
    }

    pub fn push_solid(&mut self, shape: ShapeGpu) -> Option<usize> {
        if self.shapes.len() >= MAX_SOLID_SHAPES {
            self.notice = Some(format!("Obstacle limit reached ({MAX_SOLID_SHAPES})"));
            return None;
        }
        let idx = self.shapes.len();
        self.shapes.push(shape);
        self.selection = Some(Selection::Solid(idx));
        Some(idx)
    }

    pub fn push_emitter(&mut self, emitter: EmitterGpu) -> Option<usize> {
        if self.emitters.len() >= MAX_EMITTERS {
            self.notice = Some(format!("Emitter limit reached ({MAX_EMITTERS})"));
            return None;
        }
        let idx = self.emitters.len();
        self.emitters.push(emitter);
        self.selection = Some(Selection::Emitter(idx));
        Some(idx)
    }

    pub fn paint_boundary_span(
        &mut self,
        edge: BoundaryEdge,
        b0: u8,
        b1: u8,
        kind: BoundaryKind,
        speed: f32,
    ) {
        let prev = self.selected_boundary_idx();
        let next = self.boundary.paint_span(edge, b0, b1, kind, speed, prev);
        self.selection = next.map(Selection::Boundary);
    }

    pub fn paint_boundary_hit(&mut self, hit: EdgeHit, pct: f32, kind: BoundaryKind, speed: f32) {
        let (b0, b1) = BoundaryConfig::span_for_brush(hit.t, pct);
        self.paint_boundary_span(hit.edge, b0, b1, kind, speed);
    }

    pub fn apply_boundary_brush_mode(&mut self, mode: InflowMode) {
        if let Some(idx) = self.selected_boundary_idx() {
            self.boundary.set_port_inflow_mode(idx, mode);
        }
    }

    pub fn remove_solid(&mut self, idx: usize) -> bool {
        if idx >= self.shapes.len() {
            return false;
        }
        self.shapes.remove(idx);
        self.selection = match self.selection {
            Some(Selection::Solid(s)) if s == idx => None,
            Some(Selection::Solid(s)) if s > idx => Some(Selection::Solid(s - 1)),
            other => other,
        };
        true
    }

    pub fn remove_emitter(&mut self, idx: usize) -> bool {
        if idx >= self.emitters.len() {
            return false;
        }
        self.emitters.remove(idx);
        self.selection = match self.selection {
            Some(Selection::Emitter(e)) if e == idx => None,
            Some(Selection::Emitter(e)) if e > idx => Some(Selection::Emitter(e - 1)),
            other => other,
        };
        true
    }

    pub fn remove_boundary(&mut self, idx: usize) -> bool {
        if !self.boundary.remove_port(idx) {
            return false;
        }
        self.selection = match self.selection {
            Some(Selection::Boundary(b)) if b == idx => None,
            Some(Selection::Boundary(b)) if b > idx => Some(Selection::Boundary(b - 1)),
            other => other,
        };
        true
    }

    pub fn delete_selected(&mut self) -> bool {
        match self.selection {
            Some(Selection::Solid(i)) => self.remove_solid(i),
            Some(Selection::Emitter(i)) => self.remove_emitter(i),
            Some(Selection::Boundary(i)) => self.remove_boundary(i),
            None => false,
        }
    }

    /// Copies the currently selected Solid or Emitter into a clean clipboard snapshot
    /// (zeroing transient dynamic velocities so pasted copies start cleanly at rest).
    pub fn copy_selected(&self) -> Option<ClipboardItem> {
        match self.selection? {
            Selection::Solid(i) => {
                let mut s = self.shapes.get(i)?.rest_state();
                s.set_selected(false);
                Some(ClipboardItem::Solid(s))
            }
            Selection::Emitter(i) => Some(ClipboardItem::Emitter(*self.emitters.get(i)?)),
            Selection::Boundary(_) => None,
        }
    }

    /// Pastes a clipboard Solid or Emitter at `target_uv` (or offset slightly down-right from
    /// its stored position when `target_uv` is None). Returns the pasted object's label.
    pub fn paste_item(
        &mut self,
        item: ClipboardItem,
        target_uv: Option<[f32; 2]>,
        sim_time: f32,
    ) -> Option<&'static str> {
        match item {
            ClipboardItem::Solid(mut s) => {
                let c = target_uv.unwrap_or_else(|| {
                    let cur = s.center();
                    [(cur[0] + 0.045).min(0.94), (cur[1] + 0.045).min(0.94)]
                });
                s.set_center(c);
                s = s.rest_state();
                self.push_solid(s).map(|_| s.label())
            }
            ClipboardItem::Emitter(mut e) => {
                let c = target_uv.unwrap_or_else(|| {
                    let cur = e.pos();
                    [(cur[0] + 0.045).min(0.95), (cur[1] + 0.045).min(0.95)]
                });
                e.set_pos(c);
                e.arm_one_shot(sim_time);
                self.push_emitter(e).map(|_| "Emitter")
            }
        }
    }

    /// Selection visible to the active tool: Select keeps any object; dedicated scene tools
    /// only accept their own object type.
    pub fn selection_matches_tool(&self, tool: ToolKind, sel: Selection) -> bool {
        match (tool, sel) {
            (ToolKind::Select, _) => true,
            (ToolKind::Solid, Selection::Solid(i)) => i < self.shapes.len(),
            (ToolKind::Emitter, Selection::Emitter(i)) => i < self.emitters.len(),
            (ToolKind::Boundary, Selection::Boundary(i)) => i < self.boundary.ports.len(),
            _ => false,
        }
    }

    pub fn selection_for_tool(&self, tool: ToolKind) -> Option<Selection> {
        let sel = self.selection?;
        self.selection_matches_tool(tool, sel).then_some(sel)
    }

    /// Deletes the selection only when it belongs to the active tool.
    pub fn delete_selected_for_tool(&mut self, tool: ToolKind) -> bool {
        if self.selection_for_tool(tool).is_some() {
            self.delete_selected()
        } else {
            false
        }
    }

    pub fn retain_selection_for_tool(&mut self, tool: ToolKind) {
        if self.selection_for_tool(tool).is_none() {
            self.selection = None;
        }
    }

    pub fn clear_solids(&mut self) {
        self.shapes.clear();
        if matches!(self.selection, Some(Selection::Solid(_))) {
            self.selection = None;
        }
    }

    /// Restarts one-shot trigger windows when simulation time resets to zero.
    pub fn rearm_one_shot_emitters(&mut self) {
        for emitter in &mut self.emitters {
            emitter.arm_one_shot(0.0);
        }
    }

    pub fn clear_emitters(&mut self) {
        self.emitters.clear();
        if matches!(self.selection, Some(Selection::Emitter(_))) {
            self.selection = None;
        }
    }

    pub fn reset_boundaries(&mut self) {
        self.boundary = BoundaryConfig::closed();
        if matches!(self.selection, Some(Selection::Boundary(_))) {
            self.selection = None;
        }
    }

    pub fn clear_all(&mut self) {
        self.boundary = BoundaryConfig::closed();
        self.shapes.clear();
        self.emitters.clear();
        self.selection = None;
    }

    pub fn sync_solid_flags(&mut self) {
        let sel = self.selected_solid_idx();
        for (i, shape) in self.shapes.iter_mut().enumerate() {
            shape.set_selected(sel == Some(i));
        }
    }

    pub fn clear_solid_velocities(&mut self) {
        for shape in &mut self.shapes {
            if !shape.is_dynamic() {
                shape.set_velocity([0.0, 0.0]);
            }
        }
    }

    pub fn normalize_for_mode(&mut self, mode: SolverMode) {
        self.boundary.normalize_for_mode(mode);
        for emitter in &mut self.emitters {
            emitter.normalize_for_solver_mode(mode);
        }
    }

    pub fn tick_rainbow_emitters(&mut self, time_sec: f32) {
        for (i, em) in self.emitters.iter_mut().enumerate() {
            if em.is_rainbow() {
                let phase = i as f32 * 0.7;
                let rgb = crate::tool::rainbow_rgb_f32(time_sec + phase);
                em.set_color_oklab(crate::fluid::fields::srgb_to_oklab(rgb));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_stays_consistent_across_removals_and_clears() {
        let mut scene = SceneObjects::default();
        scene.push_solid(ShapeGpu::circle(0.3, 0.5, 0.05));
        scene.push_solid(ShapeGpu::circle(0.7, 0.5, 0.05));
        assert_eq!(scene.selection, Some(Selection::Solid(1)));

        // Removing earlier solid shifts selected index down safely.
        assert!(scene.remove_solid(0));
        assert_eq!(scene.selection, Some(Selection::Solid(0)));

        // Adding emitter switches single global selection.
        scene.push_emitter(EmitterGpu::fan([0.5, 0.5], [1.0, 0.0], 0.9, 0.03));
        assert_eq!(scene.selection, Some(Selection::Emitter(0)));

        // Clearing solids preserves Emitter selection.
        scene.clear_solids();
        assert_eq!(scene.selection, Some(Selection::Emitter(0)));
        assert!(scene.delete_selected());
        assert_eq!(scene.selection, None);
        assert!(scene.emitters.is_empty());
    }

    #[test]
    fn delete_only_affects_selection_visible_for_active_tool() {
        let mut scene = SceneObjects::default();
        scene.paint_boundary_span(BoundaryEdge::Left, 0, 8, BoundaryKind::Inflow, 0.8);
        assert!(matches!(scene.selection, Some(Selection::Boundary(_))));

        scene.retain_selection_for_tool(ToolKind::Tracer);
        assert_eq!(scene.selection, None);

        scene.push_solid(ShapeGpu::circle(0.4, 0.5, 0.05));
        scene.selection = Some(Selection::Solid(0));
        assert!(!scene.delete_selected_for_tool(ToolKind::Tracer));
        assert_eq!(scene.shapes.len(), 1);
        assert!(scene.delete_selected_for_tool(ToolKind::Solid));
        assert!(scene.shapes.is_empty());
    }

    #[test]
    fn selection_is_scoped_to_matching_scene_tool() {
        let mut scene = SceneObjects::default();
        scene.push_solid(ShapeGpu::circle(0.4, 0.5, 0.05));
        scene.push_emitter(EmitterGpu::fan([0.6, 0.5], [1.0, 0.0], 0.9, 0.03));
        scene.paint_boundary_span(BoundaryEdge::Left, 0, 8, BoundaryKind::Inflow, 0.8);
        assert!(matches!(scene.selection, Some(Selection::Boundary(0))));

        assert_eq!(
            scene.selection_for_tool(ToolKind::Select),
            Some(Selection::Boundary(0))
        );
        assert_eq!(
            scene.selection_for_tool(ToolKind::Boundary),
            Some(Selection::Boundary(0))
        );
        assert_eq!(scene.selection_for_tool(ToolKind::Solid), None);
        assert_eq!(scene.selection_for_tool(ToolKind::Emitter), None);

        scene.selection = Some(Selection::Emitter(0));
        assert_eq!(
            scene.selection_for_tool(ToolKind::Emitter),
            Some(Selection::Emitter(0))
        );
        scene.retain_selection_for_tool(ToolKind::Solid);
        assert_eq!(scene.selection, None);

        scene.selection = Some(Selection::Solid(0));
        assert!(scene.delete_selected_for_tool(ToolKind::Solid));
        assert!(scene.shapes.is_empty());
        assert!(scene.emitters.len() == 1 && scene.boundary.ports.len() == 1);
    }

    #[test]
    fn rearm_one_shot_emitters_restarts_trigger_window_at_zero() {
        let mut scene = SceneObjects::default();
        let mut em = EmitterGpu::smoke([0.4, 0.5], 0.04, 0.8, [0.5, 0.5, 0.5]).with_one_shot(true);
        em.arm_one_shot(5.0);
        scene.push_emitter(em);
        scene.rearm_one_shot_emitters();
        let em = scene.emitters[0];
        assert_eq!(em.one_shot_start(), 0.0);
        assert!(em.is_one_shot_active(0.05));
        assert!(em.is_one_shot_expired(0.2));
    }
}
