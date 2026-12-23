use crate::fluid::boundary::BoundaryKind;
use crate::fluid::emitter::{MatterKind, ThermalMode};

pub use crate::input::{CanvasInputState, PendingClears};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolKind {
    Tracer,
    Stir,
    Temperature,
    Solid,
    Boundary,
    Emitter,
}

impl ToolKind {
    pub const ALL: [Self; 6] = [
        Self::Tracer,
        Self::Stir,
        Self::Temperature,
        Self::Solid,
        Self::Boundary,
        Self::Emitter,
    ];

    pub const fn key_label(self) -> &'static str {
        match self {
            Self::Tracer => "1",
            Self::Stir => "2",
            Self::Temperature => "3",
            Self::Solid => "4",
            Self::Boundary => "5",
            Self::Emitter => "6",
        }
    }

    pub const fn kicker(self) -> &'static str {
        match self {
            Self::Tracer => "TOOL 01 · MATTER",
            Self::Stir => "TOOL 02 · FLOW",
            Self::Temperature => "TOOL 03 · THERMAL",
            Self::Solid => "TOOL 04 · GEOMETRY",
            Self::Boundary => "TOOL 05 · DOMAIN",
            Self::Emitter => "TOOL 06 · EMITTER",
        }
    }

    pub const fn title(self) -> &'static str {
        match self {
            Self::Tracer => "Tracer",
            Self::Stir => "Stir",
            Self::Temperature => "Temperature",
            Self::Solid => "Solid",
            Self::Boundary => "Boundary",
            Self::Emitter => "Emitter",
        }
    }

    pub const fn card_hint(self) -> &'static str {
        match self {
            Self::Tracer => "LMB release · RMB erase/ignite · Wheel radius · Space pause",
            Self::Stir => "LMB stir momentum · RMB absorb momentum · Wheel radius · Space pause",
            Self::Temperature => "LMB heat gas · RMB cool gas · Wheel radius · Space pause",
            Self::Solid => "LMB create or drag obstacle · RMB remove · Wheel resize · Del",
            Self::Boundary => "LMB select or paint port · RMB erase · Wheel width · Del",
            Self::Emitter => "LMB click passive / drag jet / move · RMB remove · Wheel radius",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolidShapeKind {
    Circle,
    Rect,
    Capsule,
    Wedge,
    Airfoil,
}

impl SolidShapeKind {
    pub const ALL: [Self; 5] = [
        Self::Circle,
        Self::Rect,
        Self::Capsule,
        Self::Wedge,
        Self::Airfoil,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Circle => "Circle",
            Self::Rect => "Rect",
            Self::Capsule => "Capsule",
            Self::Wedge => "Wedge",
            Self::Airfoil => "Airfoil",
        }
    }

    pub const fn gpu_id(self) -> u32 {
        match self {
            Self::Circle => 1,
            Self::Rect => 2,
            Self::Capsule => 3,
            Self::Wedge => 4,
            Self::Airfoil => 5,
        }
    }

    pub const fn from_gpu_id(id: u32) -> Option<Self> {
        match id {
            1 => Some(Self::Circle),
            2 => Some(Self::Rect),
            3 => Some(Self::Capsule),
            4 => Some(Self::Wedge),
            5 => Some(Self::Airfoil),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TracerBrushMode {
    Smoke,
    Fuel,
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
    pub tracer_mode: TracerBrushMode,
    pub tracer_swatch_idx: usize,
    pub tracer_release: f32,
    pub tracer_radius_px: f32,
    pub stir_strength: f32,
    pub stir_radius_px: f32,
    pub temp_power: f32,
    pub temp_radius_px: f32,
    pub solid_shape: SolidShapeKind,
    pub solid_soft_landing_ms: f32,
    pub boundary_brush_kind: BoundaryKind,
    pub boundary_brush_pct: f32,
    pub boundary_brush_speed: f32,
    pub emitter_matter: MatterKind,
    pub emitter_swatch_idx: usize,
    pub emitter_matter_rate: f32,
    pub emitter_thermal: ThermalMode,
    pub emitter_heat_power: f32,
    pub emitter_jet_power: f32,
    pub emitter_radius_px: f32,
}

impl Default for ToolState {
    fn default() -> Self {
        Self {
            active: ToolKind::Tracer,
            context_minimized: false,
            tracer_mode: TracerBrushMode::Smoke,
            tracer_swatch_idx: 0,
            tracer_release: 0.70,
            tracer_radius_px: 18.0,
            stir_strength: 0.75,
            stir_radius_px: 26.0,
            temp_power: 0.65,
            temp_radius_px: 22.0,
            solid_shape: SolidShapeKind::Circle,
            solid_soft_landing_ms: 80.0,
            boundary_brush_kind: BoundaryKind::Inflow,
            boundary_brush_pct: 25.0,
            boundary_brush_speed: 0.85,
            emitter_matter: MatterKind::Smoke,
            emitter_swatch_idx: 0,
            emitter_matter_rate: 0.80,
            emitter_thermal: ThermalMode::Off,
            emitter_heat_power: 1.00,
            emitter_jet_power: 0.0,
            emitter_radius_px: 16.0,
        }
    }
}

impl ToolState {
    pub fn current_swatch(&self) -> TracerSwatch {
        TRACER_SWATCHES[self.tracer_swatch_idx.min(TRACER_SWATCHES.len() - 1)]
    }

    pub fn emitter_swatch(&self) -> TracerSwatch {
        TRACER_SWATCHES[self.emitter_swatch_idx.min(TRACER_SWATCHES.len() - 1)]
    }

    pub fn emitter_signed_heat(&self) -> f32 {
        match self.emitter_thermal {
            ThermalMode::Off => 0.0,
            ThermalMode::Heat => self.emitter_heat_power,
            ThermalMode::Cool => -self.emitter_heat_power,
        }
    }

    pub fn apply_emitter_template(&mut self, matter: MatterKind, thermal: ThermalMode, jet: f32) {
        self.emitter_matter = matter;
        self.emitter_thermal = thermal;
        self.emitter_jet_power = jet;
    }

    pub fn active_brush_radius_px(&self) -> f32 {
        match self.active {
            ToolKind::Tracer => self.tracer_radius_px,
            ToolKind::Stir => self.stir_radius_px,
            ToolKind::Temperature => self.temp_radius_px,
            ToolKind::Emitter => self.emitter_radius_px,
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
            ToolKind::Emitter => {
                self.emitter_radius_px = (self.emitter_radius_px + delta).clamp(8.0, 48.0);
            }
            ToolKind::Solid => {}
            ToolKind::Boundary => {
                self.boundary_brush_pct =
                    (self.boundary_brush_pct + delta_steps * 5.0).clamp(5.0, 100.0);
            }
        }
    }

    pub fn accent_rgb_f32(&self, rmb_down: bool) -> [f32; 3] {
        match self.active {
            ToolKind::Tracer => match self.tracer_mode {
                TracerBrushMode::Smoke => self.current_swatch().rgb_f32(),
                TracerBrushMode::Fuel => {
                    if rmb_down {
                        [1.0, 175.0 / 255.0, 68.0 / 255.0]
                    } else {
                        [110.0 / 255.0, 200.0 / 255.0, 1.0]
                    }
                }
            },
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
            ToolKind::Emitter => match (self.emitter_matter, self.emitter_thermal) {
                (MatterKind::Smoke, _) => self.emitter_swatch().rgb_f32(),
                (MatterKind::Fuel, _) => [110.0 / 255.0, 200.0 / 255.0, 1.0],
                (MatterKind::None, ThermalMode::Heat) => {
                    [251.0 / 255.0, 113.0 / 255.0, 133.0 / 255.0]
                }
                (MatterKind::None, ThermalMode::Cool) => {
                    [125.0 / 255.0, 211.0 / 255.0, 252.0 / 255.0]
                }
                (MatterKind::None, ThermalMode::Off) => {
                    [98.0 / 255.0, 234.0 / 255.0, 211.0 / 255.0]
                }
            },
        }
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

        tool.active = ToolKind::Emitter;
        tool.adjust_brush_radius(4.0);
        assert_eq!(tool.emitter_radius_px, 24.0);
    }
}
