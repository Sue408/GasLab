use crate::config::{FIXED_DT, SimConfig, ToneMapKind, ViewLayoutState};
use crate::fluid::GpuFluid;
use crate::fluid::boundary::{BoundaryConfig, BoundaryEdge, BoundaryKind};
use crate::fluid::emitter::{EmitterGpu, MAX_EMITTERS};
use crate::fluid::fields::{GridDims, SourceUniform, srgb_to_oklab};
use crate::fluid::solid::{MAX_SOLID_SHAPES, ShapeGpu};
use crate::presets::PresetId;
use crate::tool::{ToolKind, ToolState};
use crate::ui::UiAction;
use winit::keyboard::KeyCode;

#[allow(clippy::too_many_arguments)]
pub fn apply_ui_action(
    action: UiAction,
    sim: &mut SimConfig,
    views: &mut ViewLayoutState,
    tool: &mut ToolState,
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
    canvas_input: &mut CanvasInputState,
    prev_sim_uv: &mut Option<[f32; 2]>,
    pending: &mut PendingClears,
    tune_open: &mut bool,
    presets_open: &mut bool,
) {
    let mut select_tool = |kind: ToolKind| {
        tool.active = kind;
        canvas_input.cancel_interaction();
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
                canvas_input.cancel_interaction();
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
        shapes: &mut Vec<ShapeGpu>,
        emitters: &mut Vec<EmitterGpu>,
        boundary: &mut BoundaryConfig,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if self.reset_all {
            shapes.clear();
            emitters.clear();
            *boundary = BoundaryConfig::closed();
            fluid.boundary = boundary.clone();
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
            shapes.clear();
            fluid.clear_solids(encoder);
            self.solids = false;
            any = true;
        }
        if self.boundaries {
            *boundary = BoundaryConfig::closed();
            fluid.boundary = boundary.clone();
            self.boundaries = false;
        }
        if self.emitters {
            emitters.clear();
            self.emitters = false;
        }
        if any {
            fluid.encode_reduce(encoder);
            fluid.schedule_stats_copy(encoder);
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct CanvasInputState {
    pub pointer_pt: Option<[f32; 2]>,
    pub pointer_uv: Option<[f32; 2]>,
    pub lmb_down: bool,
    pub rmb_down: bool,
    pub lmb_just_pressed: bool,
    pub drag_origin_uv: Option<[f32; 2]>,
}

impl CanvasInputState {
    pub fn panel_flags(&self, tool: &ToolState, tone_map: ToneMapKind) -> u32 {
        let tone_bits = match tone_map {
            ToneMapKind::Agx => 0u32,
            ToneMapKind::Filmic => 1u32,
            ToneMapKind::Linear => 2u32,
        };
        let bc_tool = tool.active == ToolKind::Boundary;
        let hide_brush = tool.active == ToolKind::Emitter && self.lmb_down;
        u32::from(self.lmb_down)
            | (u32::from(self.rmb_down) << 1)
            | (tone_bits << 3)
            | (u32::from(bc_tool) << 5)
            | (u32::from(hide_brush) << 6)
    }

    pub fn cancel_interaction(&mut self) {
        self.lmb_down = false;
        self.rmb_down = false;
        self.lmb_just_pressed = false;
        self.drag_origin_uv = None;
    }

    pub fn active_solid_preview(&self, tool: &ToolState) -> Option<ShapeGpu> {
        if tool.active != ToolKind::Solid || !self.lmb_down {
            return None;
        }
        ShapeGpu::from_drag(tool.solid_shape, self.drag_origin_uv?, self.pointer_uv?)
    }

    pub fn active_emitter_preview(&self, tool: &ToolState, sim_side_pt: f32) -> Option<EmitterGpu> {
        if tool.active != ToolKind::Emitter || !self.lmb_down {
            return None;
        }
        let origin = self.drag_origin_uv?;
        let current = self.pointer_uv.unwrap_or(origin);
        let radius_uv = (tool.emitter_radius_px / sim_side_pt.max(1.0)).clamp(0.008, 0.16);
        let color = srgb_to_oklab(tool.emitter_swatch().rgb_f32());
        Some(EmitterGpu::from_drag(
            tool.active_emitter_kind(),
            origin,
            current,
            radius_uv,
            tool.emitter_strength,
            color,
        ))
    }

    pub fn hovered_emitter(&self, tool: &ToolState, emitters: &[EmitterGpu]) -> Option<usize> {
        if tool.active != ToolKind::Emitter || self.lmb_down {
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

    pub fn apply_boundary_drag(&self, tool: &ToolState, boundary: &mut BoundaryConfig) {
        if tool.active != ToolKind::Boundary || (!self.lmb_down && !self.rmb_down) {
            return;
        }
        let Some(pos) = self.pointer_uv else {
            return;
        };
        let Some(hit) = BoundaryConfig::hit_test_edge(pos) else {
            return;
        };
        let (b0, b1) = BoundaryConfig::span_for_brush(hit.t, tool.boundary_brush_pct);
        if self.rmb_down {
            boundary.paint_span(hit.edge, b0, b1, BoundaryKind::Wall, 0.0);
        } else if self.lmb_down {
            boundary.paint_span(
                hit.edge,
                b0,
                b1,
                tool.boundary_brush_kind,
                tool.boundary_brush_speed,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn handle_mouse_button(
        &mut self,
        tool: &mut ToolState,
        shapes: &mut Vec<ShapeGpu>,
        emitters: &mut Vec<EmitterGpu>,
        boundary: &mut BoundaryConfig,
        prev_sim_uv: &mut Option<[f32; 2]>,
        sim_side_pt: f32,
        button: winit::event::MouseButton,
        pressed: bool,
    ) {
        if tool.active == ToolKind::Boundary {
            self.handle_boundary_button(tool, boundary, button, pressed);
            return;
        }
        match button {
            winit::event::MouseButton::Left => {
                if pressed && !self.lmb_down {
                    self.lmb_just_pressed = true;
                }
                if !pressed {
                    if let Some(shape) = self.active_solid_preview(tool)
                        && shapes.len() < MAX_SOLID_SHAPES
                    {
                        shapes.push(shape);
                    } else if let Some(emitter) = self.active_emitter_preview(tool, sim_side_pt)
                        && emitters.len() < MAX_EMITTERS
                    {
                        emitters.push(emitter);
                    }
                }
                self.lmb_down = pressed;
                if pressed {
                    *prev_sim_uv = self.pointer_uv;
                    self.drag_origin_uv = self.pointer_uv;
                } else {
                    self.drag_origin_uv = None;
                }
            }
            winit::event::MouseButton::Right => {
                if pressed && let Some(pos) = self.pointer_uv {
                    if tool.active == ToolKind::Solid
                        && let Some(idx) = shapes.iter().rposition(|s| s.contains(pos))
                    {
                        shapes.remove(idx);
                    } else if tool.active == ToolKind::Emitter
                        && let Some(idx) = emitters.iter().rposition(|e| e.contains(pos))
                    {
                        emitters.remove(idx);
                    }
                }
                self.rmb_down = pressed;
                if pressed {
                    *prev_sim_uv = self.pointer_uv;
                }
            }
            _ => {}
        }
    }

    fn handle_boundary_button(
        &mut self,
        tool: &mut ToolState,
        boundary: &mut BoundaryConfig,
        button: winit::event::MouseButton,
        pressed: bool,
    ) {
        match button {
            winit::event::MouseButton::Left => {
                self.lmb_down = pressed;
                if pressed
                    && let Some(pos) = self.pointer_uv
                    && let Some(hit) = BoundaryConfig::hit_test_edge(pos)
                {
                    if let Some(idx) = boundary.port_index_at(hit.edge, hit.bin)
                        && boundary.ports[idx].kind == tool.boundary_brush_kind
                    {
                        boundary.selected = Some(idx);
                        if boundary.ports[idx].kind == BoundaryKind::Inflow {
                            tool.boundary_brush_speed = boundary.ports[idx].speed;
                        }
                    } else {
                        let (b0, b1) =
                            BoundaryConfig::span_for_brush(hit.t, tool.boundary_brush_pct);
                        boundary.paint_span(
                            hit.edge,
                            b0,
                            b1,
                            tool.boundary_brush_kind,
                            tool.boundary_brush_speed,
                        );
                    }
                }
            }
            winit::event::MouseButton::Right => {
                self.rmb_down = pressed;
                if pressed {
                    self.apply_boundary_drag(tool, boundary);
                }
            }
            _ => {}
        }
    }

    pub fn build_source_uniform(
        &mut self,
        tool: &ToolState,
        prev_sim_uv: &mut Option<[f32; 2]>,
        dims: GridDims,
        sim_side_pt: f32,
        substeps: u32,
    ) -> (SourceUniform, bool) {
        let mut src = SourceUniform {
            dt: FIXED_DT,
            vel_n: dims.vel_n,
            tracer_n: dims.tracer_n,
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

        // Single click in Tracer mode emits a crisp finite puff even on brief taps.
        if mode == 1 && just_clicked {
            src.dt = (FIXED_DT * 3.5).min(0.04);
        }

        src.pos_uv = pos;
        src.prev_uv = prev;
        src.delta_uv = delta;
        src.radius_uv = radius_uv;
        src.strength = strength;
        src.color_oklab = srgb_to_oklab(tool.current_swatch().rgb_f32());
        src.mode = mode;
        (src, true)
    }
}
