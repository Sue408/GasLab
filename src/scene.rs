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

    /// Deletes the selection only when it belongs to the active tool's visible context.
    pub fn delete_selected_for_tool(&mut self, tool: ToolKind) -> bool {
        if self.selection_tool() == Some(tool) {
            self.delete_selected()
        } else {
            false
        }
    }

    pub fn retain_selection_for_tool(&mut self, tool: ToolKind) {
        if self.selection.is_some() && self.selection_tool() != Some(tool) {
            self.selection = None;
        }
    }

    fn selection_tool(&self) -> Option<ToolKind> {
        match self.selection? {
            Selection::Solid(_) => Some(ToolKind::Solid),
            Selection::Emitter(_) => Some(ToolKind::Emitter),
            Selection::Boundary(_) => Some(ToolKind::Boundary),
        }
    }

    pub fn clear_solids(&mut self) {
        self.shapes.clear();
        if matches!(self.selection, Some(Selection::Solid(_))) {
            self.selection = None;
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
}
