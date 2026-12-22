use crate::config::FIXED_DT;
use crate::fluid::boundary::{BoundaryConfig, BoundaryKind};
use crate::fluid::fields::{GridDims, SourceUniform, srgb_to_oklab};
use crate::fluid::solid::{MAX_SOLID_SHAPES, ShapeGpu};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolKind {
    Tracer,
    Stir,
    Temperature,
    Solid,
    Boundary,
}

impl ToolKind {
    pub const ALL: [Self; 5] = [
        Self::Tracer,
        Self::Stir,
        Self::Temperature,
        Self::Solid,
        Self::Boundary,
    ];

    pub const fn key_label(self) -> &'static str {
        match self {
            Self::Tracer => "1",
            Self::Stir => "2",
            Self::Temperature => "3",
            Self::Solid => "4",
            Self::Boundary => "5",
        }
    }

    pub const fn kicker(self) -> &'static str {
        match self {
            Self::Tracer => "TOOL 01 · SMOKE",
            Self::Stir => "TOOL 02 · FLOW",
            Self::Temperature => "TOOL 03 · THERMAL",
            Self::Solid => "TOOL 04 · GEOMETRY",
            Self::Boundary => "TOOL 05 · DOMAIN",
        }
    }

    pub const fn title(self) -> &'static str {
        match self {
            Self::Tracer => "Tracer",
            Self::Stir => "Stir",
            Self::Temperature => "Temperature",
            Self::Solid => "Solid",
            Self::Boundary => "Boundary",
        }
    }

    pub const fn card_hint(self) -> &'static str {
        match self {
            Self::Tracer => "LMB release tracer · RMB erase · Wheel radius · Space pause",
            Self::Stir => "LMB stir momentum · RMB absorb momentum · Wheel radius · Space pause",
            Self::Temperature => "LMB heat gas · RMB cool gas · Wheel radius · Space pause",
            Self::Solid => "LMB drag obstacle · RMB remove · Space pause",
            Self::Boundary => "LMB click edge to cycle · RMB reset edge · Space pause",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolidShapeKind {
    Circle,
    Rect,
}

#[derive(Debug, Clone, Copy)]
pub struct TracerSwatch {
    pub name: &'static str,
    pub rgb: [u8; 3],
}

impl TracerSwatch {
    pub fn rgb_f32(self) -> [f32; 3] {
        [
            self.rgb[0] as f32 / 255.0,
            self.rgb[1] as f32 / 255.0,
            self.rgb[2] as f32 / 255.0,
        ]
    }
}

pub const TRACER_SWATCHES: [TracerSwatch; 5] = [
    TracerSwatch {
        name: "Cyan",
        rgb: [98, 234, 211],
    },
    TracerSwatch {
        name: "Amber",
        rgb: [246, 189, 79],
    },
    TracerSwatch {
        name: "Rose",
        rgb: [251, 113, 133],
    },
    TracerSwatch {
        name: "Violet",
        rgb: [196, 181, 253],
    },
    TracerSwatch {
        name: "White",
        rgb: [241, 245, 249],
    },
];

#[derive(Debug, Clone)]
pub struct ToolState {
    pub active: ToolKind,
    pub context_minimized: bool,
    pub tracer_swatch_idx: usize,
    pub tracer_release: f32,
    pub tracer_radius_px: f32,
    pub stir_strength: f32,
    pub stir_radius_px: f32,
    pub temp_power: f32,
    pub temp_radius_px: f32,
    pub solid_shape: SolidShapeKind,
    pub solid_soft_landing_ms: f32,
}

impl Default for ToolState {
    fn default() -> Self {
        Self {
            active: ToolKind::Tracer,
            context_minimized: false,
            tracer_swatch_idx: 0,
            tracer_release: 0.60,
            tracer_radius_px: 18.0,
            stir_strength: 0.70,
            stir_radius_px: 26.0,
            temp_power: 0.45,
            temp_radius_px: 22.0,
            solid_shape: SolidShapeKind::Circle,
            solid_soft_landing_ms: 80.0,
        }
    }
}

impl ToolState {
    pub fn current_swatch(&self) -> TracerSwatch {
        TRACER_SWATCHES[self.tracer_swatch_idx.min(TRACER_SWATCHES.len() - 1)]
    }

    pub fn active_brush_radius_px(&self) -> f32 {
        match self.active {
            ToolKind::Tracer => self.tracer_radius_px,
            ToolKind::Stir => self.stir_radius_px,
            ToolKind::Temperature => self.temp_radius_px,
            ToolKind::Solid | ToolKind::Boundary => 24.0,
        }
    }

    pub fn adjust_brush_radius(&mut self, delta_steps: f32) {
        let delta = delta_steps * 2.0;
        match self.active {
            ToolKind::Tracer => {
                self.tracer_radius_px = (self.tracer_radius_px + delta).clamp(6.0, 42.0);
            }
            ToolKind::Stir => {
                self.stir_radius_px = (self.stir_radius_px + delta).clamp(8.0, 52.0);
            }
            ToolKind::Temperature => {
                self.temp_radius_px = (self.temp_radius_px + delta).clamp(8.0, 48.0);
            }
            ToolKind::Solid | ToolKind::Boundary => {}
        }
    }

    pub fn accent_rgb_f32(&self, rmb_down: bool) -> [f32; 3] {
        match self.active {
            ToolKind::Tracer => self.current_swatch().rgb_f32(),
            ToolKind::Stir => {
                if rmb_down {
                    [148.0 / 255.0, 163.0 / 255.0, 184.0 / 255.0]
                } else {
                    [98.0 / 255.0, 234.0 / 255.0, 211.0 / 255.0]
                }
            }
            ToolKind::Temperature => {
                if rmb_down {
                    [125.0 / 255.0, 211.0 / 255.0, 252.0 / 255.0]
                } else {
                    [251.0 / 255.0, 113.0 / 255.0, 133.0 / 255.0]
                }
            }
            ToolKind::Solid => [246.0 / 255.0, 189.0 / 255.0, 79.0 / 255.0],
            ToolKind::Boundary => [98.0 / 255.0, 234.0 / 255.0, 211.0 / 255.0],
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct PendingClears {
    pub tracer: bool,
    pub flow: bool,
    pub solids: bool,
    pub reset_all: bool,
}

impl PendingClears {
    pub fn apply(
        &mut self,
        fluid: &mut crate::fluid::GpuFluid,
        shapes: &mut Vec<ShapeGpu>,
        boundary: &mut BoundaryConfig,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if self.reset_all {
            shapes.clear();
            *boundary = BoundaryConfig::closed();
            fluid.boundary = *boundary;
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
        if self.solids {
            shapes.clear();
            fluid.clear_solids(encoder);
            self.solids = false;
            any = true;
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

    pub fn handle_mouse_button(
        &mut self,
        tool: &ToolState,
        shapes: &mut Vec<ShapeGpu>,
        boundary: &mut BoundaryConfig,
        prev_sim_uv: &mut Option<[f32; 2]>,
        button: winit::event::MouseButton,
        pressed: bool,
    ) {
        if tool.active == ToolKind::Boundary {
            if pressed
                && let Some(pos) = self.pointer_uv
                && let Some(edge) = BoundaryConfig::hit_test_edge(pos)
            {
                match button {
                    winit::event::MouseButton::Left => boundary.cycle_edge(edge),
                    winit::event::MouseButton::Right => boundary.set_edge(edge, BoundaryKind::Wall),
                    _ => {}
                }
            }
            return;
        }
        match button {
            winit::event::MouseButton::Left => {
                if pressed && !self.lmb_down {
                    self.lmb_just_pressed = true;
                }
                if !pressed
                    && let Some(shape) = self.active_solid_preview(tool)
                    && shapes.len() < MAX_SOLID_SHAPES
                {
                    shapes.push(shape);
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
                if pressed
                    && tool.active == ToolKind::Solid
                    && let Some(pos) = self.pointer_uv
                    && let Some(idx) = shapes.iter().rposition(|s| s.contains(pos))
                {
                    shapes.remove(idx);
                }
                self.rmb_down = pressed;
                if pressed {
                    *prev_sim_uv = self.pointer_uv;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wheel_adjusts_and_clamps_active_tool_brush() {
        let mut tool = ToolState::default();
        tool.adjust_brush_radius(100.0);
        assert_eq!(tool.tracer_radius_px, 42.0);
        tool.adjust_brush_radius(-100.0);
        assert_eq!(tool.tracer_radius_px, 6.0);

        tool.active = ToolKind::Stir;
        tool.adjust_brush_radius(3.0);
        assert_eq!(tool.stir_radius_px, 32.0);
    }
}
