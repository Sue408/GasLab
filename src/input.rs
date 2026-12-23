use crate::config::{FIXED_DT, SolverMode, ToneMapKind};
use crate::fluid::boundary::{BoundaryConfig, BoundaryEdge, BoundaryKind};
use crate::fluid::emitter::EmitterGpu;
use crate::fluid::fields::{GridDims, SourceUniform, srgb_to_oklab};
use crate::fluid::solid::ShapeGpu;
use crate::scene::{SceneObjects, Selection};
use crate::tool::{ToolKind, ToolState, TracerBrushMode};

pub use crate::actions::{ActionCtx, PendingClears, apply_ui_action, handle_key_code};

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum DragMode {
    #[default]
    None,
    CreateSolid {
        origin: [f32; 2],
    },
    MoveSolid {
        idx: usize,
        offset: [f32; 2],
        prev_center: [f32; 2],
    },
    RotateSolid {
        idx: usize,
    },
    CreateEmitter {
        origin: [f32; 2],
    },
    MoveEmitter {
        idx: usize,
        offset: [f32; 2],
    },
    AimEmitter {
        idx: usize,
    },
    SelectBoundary {
        edge: BoundaryEdge,
        start_bin: u8,
    },
    PaintBoundary,
    EraseBoundary,
}

/// Returns the UV position of the direct-manipulation rotation handle for a non-circle obstacle.
pub fn solid_rot_handle_uv(shape: &ShapeGpu, sim_side_pt: f32) -> Option<[f32; 2]> {
    if shape.is_circle() || shape.meta[0] == 0 {
        return None;
    }
    let c = shape.center();
    let cs = shape.xform[0];
    let sn = shape.xform[1];
    let stem = shape.geom[2].max(0.03) + 18.0 / sim_side_pt.max(120.0);
    Some([c[0] + cs * stem, c[1] + sn * stem])
}

#[derive(Debug, Default, Clone)]
pub struct CanvasInputState {
    pub pointer_pt: Option<[f32; 2]>,
    pub pointer_uv: Option<[f32; 2]>,
    pub lmb_down: bool,
    pub rmb_down: bool,
    pub lmb_just_pressed: bool,
    pub drag: DragMode,
}

impl CanvasInputState {
    pub fn panel_flags(
        &self,
        tool: &ToolState,
        tone_map: ToneMapKind,
        solver_mode: SolverMode,
        chamber_light: bool,
    ) -> u32 {
        let tone_bits = match tone_map {
            ToneMapKind::Agx => 0u32,
            ToneMapKind::Filmic => 1u32,
            ToneMapKind::Linear => 2u32,
        };
        let bc_tool = tool.active == ToolKind::Boundary;
        let hide_brush = matches!(tool.active, ToolKind::Solid | ToolKind::Boundary)
            || (tool.active == ToolKind::Emitter && !matches!(self.drag, DragMode::None));
        let is_comp = solver_mode == SolverMode::Compressible;
        u32::from(self.lmb_down)
            | (u32::from(self.rmb_down) << 1)
            | (tone_bits << 3)
            | (u32::from(bc_tool) << 5)
            | (u32::from(hide_brush) << 6)
            | (u32::from(is_comp) << 7)
            | (u32::from(chamber_light) << 8)
    }

    pub fn is_dragging(&self) -> bool {
        self.lmb_down || self.rmb_down || !matches!(self.drag, DragMode::None)
    }

    pub fn cancel_interaction(&mut self) {
        self.lmb_down = false;
        self.rmb_down = false;
        self.lmb_just_pressed = false;
        self.drag = DragMode::None;
    }

    pub fn active_solid_preview(&self, tool: &ToolState) -> Option<ShapeGpu> {
        let DragMode::CreateSolid { origin } = self.drag else {
            return None;
        };
        ShapeGpu::from_drag(tool.solid_shape, origin, self.pointer_uv?)
    }

    pub fn active_emitter_preview(
        &self,
        tool: &ToolState,
        sim_side_pt: f32,
        time_sec: f32,
    ) -> Option<EmitterGpu> {
        let DragMode::CreateEmitter { origin } = self.drag else {
            return None;
        };
        let cur = self.pointer_uv.unwrap_or(origin);
        let r = (tool.emitter_radius_px / sim_side_pt.max(1.0)).clamp(0.008, 0.16);
        let col = srgb_to_oklab(tool.emitter_color.resolve_rgb_f32(time_sec));
        Some(
            EmitterGpu::from_drag(
                origin,
                cur,
                r,
                tool.emitter_matter,
                tool.emitter_matter_rate,
                col,
                tool.emitter_signed_heat(),
                tool.emitter_jet_power,
            )
            .with_rainbow(tool.emitter_color.rainbow),
        )
    }

    pub fn hovered_emitter(&self, tool: &ToolState, emitters: &[EmitterGpu]) -> Option<usize> {
        if tool.active != ToolKind::Emitter || !matches!(self.drag, DragMode::None) {
            return None;
        }
        let pos = self.pointer_uv?;
        emitters.iter().rposition(|e| e.contains(pos))
    }

    pub fn active_boundary_hover(
        &self,
        tool: &ToolState,
    ) -> Option<(BoundaryEdge, u8, u8, BoundaryKind)> {
        if tool.active != ToolKind::Boundary {
            return None;
        }
        let hit = BoundaryConfig::hit_test_edge(self.pointer_uv?)?;
        let (b0, b1) = BoundaryConfig::span_for_brush(hit.t, tool.boundary_brush_pct);
        let kind = if self.rmb_down {
            BoundaryKind::Wall
        } else {
            tool.boundary_brush_kind
        };
        Some((hit.edge, b0, b1, kind))
    }

    pub fn handle_cursor_moved(&mut self, tool: &ToolState, scene: &mut SceneObjects) {
        let Some(pos) = self.pointer_uv else {
            return;
        };
        match self.drag {
            DragMode::MoveSolid { idx, offset, .. } => {
                if let Some(shape) = scene.shapes.get_mut(idx) {
                    shape.set_center([pos[0] - offset[0], pos[1] - offset[1]]);
                }
            }
            DragMode::RotateSolid { idx } => {
                if let Some(shape) = scene.shapes.get_mut(idx) {
                    let c = shape.center();
                    let dx = pos[0] - c[0];
                    let dy = pos[1] - c[1];
                    if dx * dx + dy * dy > 1e-6 {
                        shape.set_angle_deg(dy.atan2(dx).to_degrees());
                    }
                }
            }
            DragMode::MoveEmitter { idx, offset } => {
                if let Some(em) = scene.emitters.get_mut(idx) {
                    em.set_pos([pos[0] - offset[0], pos[1] - offset[1]]);
                }
            }
            DragMode::AimEmitter { idx } => {
                if let Some(em) = scene.emitters.get_mut(idx) {
                    let c = em.pos();
                    em.set_jet_dir([pos[0] - c[0], pos[1] - c[1]]);
                }
            }
            DragMode::SelectBoundary { edge, start_bin } => {
                if let Some(hit) = BoundaryConfig::hit_test_edge(pos)
                    && (hit.edge != edge || hit.bin.abs_diff(start_bin) >= 2)
                {
                    self.drag = DragMode::PaintBoundary;
                    scene.paint_boundary_hit(
                        hit,
                        tool.boundary_brush_pct,
                        tool.boundary_brush_kind,
                        tool.boundary_brush_speed,
                    );
                    scene.apply_boundary_brush_mode(tool.boundary_brush_mode);
                }
            }
            DragMode::PaintBoundary => {
                if let Some(hit) = BoundaryConfig::hit_test_edge(pos) {
                    scene.paint_boundary_hit(
                        hit,
                        tool.boundary_brush_pct,
                        tool.boundary_brush_kind,
                        tool.boundary_brush_speed,
                    );
                    scene.apply_boundary_brush_mode(tool.boundary_brush_mode);
                }
            }
            DragMode::EraseBoundary => {
                if let Some(hit) = BoundaryConfig::hit_test_edge(pos) {
                    scene.paint_boundary_hit(hit, tool.boundary_brush_pct, BoundaryKind::Wall, 0.0);
                }
            }
            DragMode::None | DragMode::CreateSolid { .. } | DragMode::CreateEmitter { .. } => {}
        }
    }

    /// Updates per-shape drag velocities before GPU upload so dragged obstacles stir the gas.
    pub fn update_solid_drag_velocities(&mut self, scene: &mut SceneObjects, substeps: u32) {
        scene.clear_solid_velocities();
        if let DragMode::MoveSolid {
            idx,
            ref mut prev_center,
            ..
        } = self.drag
            && let Some(shape) = scene.shapes.get_mut(idx)
        {
            let cur = shape.center();
            if substeps > 0 {
                let dt_frame = (FIXED_DT * substeps as f32).max(FIXED_DT);
                shape.set_velocity([
                    (cur[0] - prev_center[0]) / dt_frame,
                    (cur[1] - prev_center[1]) / dt_frame,
                ]);
            }
            *prev_center = cur;
        }
    }

    pub fn handle_mouse_wheel(
        &self,
        tool: &mut ToolState,
        scene: &mut SceneObjects,
        delta_steps: f32,
        sim_side_pt: f32,
    ) {
        if tool.active == ToolKind::Solid
            && let Some(idx) = scene.selected_solid_idx()
        {
            scene.shapes[idx].adjust_size(delta_steps * 0.008);
            return;
        }
        if tool.active == ToolKind::Emitter
            && let Some(idx) = scene.selected_emitter_idx()
        {
            let step_uv = (delta_steps * 2.0) / sim_side_pt.max(1.0);
            let next_r = scene.emitters[idx].radius_uv() + step_uv;
            scene.emitters[idx].set_radius_uv(next_r);
            return;
        }
        tool.adjust_brush_radius(delta_steps);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn handle_mouse_button(
        &mut self,
        tool: &mut ToolState,
        scene: &mut SceneObjects,
        prev_sim_uv: &mut Option<[f32; 2]>,
        sim_side_pt: f32,
        time_sec: f32,
        button: winit::event::MouseButton,
        pressed: bool,
    ) {
        match button {
            winit::event::MouseButton::Left => {
                if pressed && !self.lmb_down {
                    self.lmb_just_pressed = true;
                }
                self.lmb_down = pressed;
                if pressed {
                    *prev_sim_uv = self.pointer_uv;
                    self.begin_left_drag(tool, scene, sim_side_pt);
                } else {
                    self.finish_left_drag(tool, scene, sim_side_pt, time_sec);
                }
            }
            winit::event::MouseButton::Right => {
                self.rmb_down = pressed;
                if pressed {
                    *prev_sim_uv = self.pointer_uv;
                    self.begin_right_action(tool, scene);
                } else if matches!(self.drag, DragMode::EraseBoundary) {
                    self.drag = DragMode::None;
                }
            }
            _ => {}
        }
    }

    fn begin_left_drag(
        &mut self,
        tool: &mut ToolState,
        scene: &mut SceneObjects,
        sim_side_pt: f32,
    ) {
        let Some(pos) = self.pointer_uv else { return };
        match tool.active {
            ToolKind::Solid => {
                if let Some(sel) = scene.selected_solid_idx()
                    && let Some(h) = solid_rot_handle_uv(&scene.shapes[sel], sim_side_pt)
                {
                    let hit_r = 12.0 / sim_side_pt.max(120.0);
                    let dx = pos[0] - h[0];
                    let dy = pos[1] - h[1];
                    if dx * dx + dy * dy <= hit_r * hit_r {
                        self.drag = DragMode::RotateSolid { idx: sel };
                        return;
                    }
                }
                if let Some(idx) = scene.shapes.iter().rposition(|s| s.contains(pos)) {
                    scene.selection = Some(Selection::Solid(idx));
                    let c = scene.shapes[idx].center();
                    self.drag = DragMode::MoveSolid {
                        idx,
                        offset: [pos[0] - c[0], pos[1] - c[1]],
                        prev_center: c,
                    };
                } else {
                    scene.selection = None;
                    self.drag = DragMode::CreateSolid { origin: pos };
                }
            }
            ToolKind::Emitter => {
                if let Some(sel) = scene.selected_emitter_idx()
                    && scene.emitters[sel].hits_aim_handle(pos, sim_side_pt)
                {
                    self.drag = DragMode::AimEmitter { idx: sel };
                } else if let Some(idx) = scene.emitters.iter().rposition(|e| e.contains(pos)) {
                    scene.selection = Some(Selection::Emitter(idx));
                    let c = scene.emitters[idx].pos();
                    self.drag = DragMode::MoveEmitter {
                        idx,
                        offset: [pos[0] - c[0], pos[1] - c[1]],
                    };
                } else {
                    scene.selection = None;
                    self.drag = DragMode::CreateEmitter { origin: pos };
                }
            }
            ToolKind::Boundary => {
                if let Some(hit) = BoundaryConfig::hit_test_edge(pos) {
                    if let Some(idx) = scene.boundary.port_index_at(hit.edge, hit.bin) {
                        scene.selection = Some(Selection::Boundary(idx));
                        let port = scene.boundary.ports[idx];
                        if port.kind == BoundaryKind::Inflow {
                            tool.boundary_brush_speed = port.speed;
                        }
                        self.drag = DragMode::SelectBoundary {
                            edge: hit.edge,
                            start_bin: hit.bin,
                        };
                    } else {
                        scene.paint_boundary_hit(
                            hit,
                            tool.boundary_brush_pct,
                            tool.boundary_brush_kind,
                            tool.boundary_brush_speed,
                        );
                        scene.apply_boundary_brush_mode(tool.boundary_brush_mode);
                        self.drag = DragMode::PaintBoundary;
                    }
                } else {
                    scene.selection = None;
                }
            }
            _ => {}
        }
    }

    fn finish_left_drag(
        &mut self,
        tool: &ToolState,
        scene: &mut SceneObjects,
        sim_side_pt: f32,
        time_sec: f32,
    ) {
        if let Some(shape) = self.active_solid_preview(tool) {
            scene.push_solid(shape);
        } else if let Some(emitter) = self.active_emitter_preview(tool, sim_side_pt, time_sec) {
            scene.push_emitter(emitter);
        }
        scene.clear_solid_velocities();
        self.drag = DragMode::None;
    }

    fn begin_right_action(&mut self, tool: &ToolState, scene: &mut SceneObjects) {
        let Some(pos) = self.pointer_uv else { return };
        match tool.active {
            ToolKind::Solid => {
                if let Some(idx) = scene.shapes.iter().rposition(|s| s.contains(pos)) {
                    scene.remove_solid(idx);
                }
            }
            ToolKind::Emitter => {
                if let Some(idx) = scene.emitters.iter().rposition(|e| e.contains(pos)) {
                    scene.remove_emitter(idx);
                }
            }
            ToolKind::Boundary => {
                if let Some(hit) = BoundaryConfig::hit_test_edge(pos) {
                    scene.paint_boundary_hit(hit, tool.boundary_brush_pct, BoundaryKind::Wall, 0.0);
                    self.drag = DragMode::EraseBoundary;
                }
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_source_uniform(
        &mut self,
        tool: &ToolState,
        prev_sim_uv: &mut Option<[f32; 2]>,
        _dims: GridDims,
        sim_side_pt: f32,
        substeps: u32,
        time_sec: f32,
        solver_mode: SolverMode,
    ) -> (SourceUniform, bool) {
        let mut src = SourceUniform {
            dt: FIXED_DT,
            ..Default::default()
        };

        let Some(pos) = self.pointer_uv else {
            *prev_sim_uv = None;
            self.lmb_just_pressed = false;
            return (src, false);
        };

        let prev = prev_sim_uv.unwrap_or(pos);
        *prev_sim_uv = Some(pos);

        let inv_steps = 1.0 / (substeps.max(1) as f32);
        let delta = [
            (pos[0] - prev[0]) * inv_steps,
            (pos[1] - prev[1]) * inv_steps,
        ];
        let radius_uv = (tool.active_brush_radius_px() / sim_side_pt.max(1.0)).clamp(0.008, 0.25);

        let (mode, strength) = match tool.active {
            ToolKind::Tracer
                if tool.tracer_mode == TracerBrushMode::Fuel
                    && self.lmb_down
                    && solver_mode != SolverMode::Compressible =>
            {
                (7u32, tool.tracer_release)
            }
            ToolKind::Tracer
                if tool.tracer_mode == TracerBrushMode::Fuel
                    && self.rmb_down
                    && solver_mode != SolverMode::Compressible =>
            {
                (8u32, 1.0)
            }
            ToolKind::Tracer
                if tool.tracer_mode == TracerBrushMode::Fuel
                    && (self.lmb_down || self.rmb_down) =>
            {
                return (src, false);
            }
            ToolKind::Tracer if self.lmb_down => (1u32, tool.tracer_release),
            ToolKind::Tracer if self.rmb_down => (2u32, 1.0),
            ToolKind::Stir if self.lmb_down => (3u32, tool.stir_strength),
            ToolKind::Stir if self.rmb_down => (6u32, tool.stir_strength),
            ToolKind::Temperature if self.lmb_down => (4u32, tool.temp_power),
            ToolKind::Temperature if self.rmb_down => (5u32, tool.temp_power),
            _ => (0u32, 0.0),
        };

        let just_clicked = self.lmb_just_pressed;
        self.lmb_just_pressed = false;
        if mode == 0 {
            return (src, false);
        }

        if (mode == 1 || mode == 7) && just_clicked {
            src.dt = (FIXED_DT * 3.5).min(0.04);
        }

        src.pos_uv = pos;
        src.prev_uv = prev;
        src.delta_uv = delta;
        src.radius_uv = radius_uv;
        src.strength = strength;
        src.color_oklab = srgb_to_oklab(tool.tracer_color.resolve_rgb_f32(time_sec));
        src.mode = mode;
        (src, true)
    }
}
