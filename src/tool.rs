use crate::config::SolverMode;
use crate::fluid::boundary::{BoundaryKind, InflowMode};
use crate::fluid::emitter::{EmitterModMode, MatterKind, ThermalMode};

pub use crate::input::{CanvasInputState, PendingClears};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolKind {
    Select,
    Tracer,
    Stir,
    Temperature,
    Solid,
    Boundary,
    Emitter,
}

impl ToolKind {
    pub const ALL: [Self; 7] = [
        Self::Select,
        Self::Tracer,
        Self::Stir,
        Self::Temperature,
        Self::Solid,
        Self::Boundary,
        Self::Emitter,
    ];

    pub const fn is_scene_tool(self) -> bool {
        matches!(
            self,
            Self::Select | Self::Solid | Self::Boundary | Self::Emitter
        )
    }

    pub const fn key_label(self) -> &'static str {
        match self {
            Self::Select => "S",
            Self::Tracer => "1",
            Self::Stir => "2",
            Self::Temperature => "3",
            Self::Solid => "4",
            Self::Boundary => "5",
            Self::Emitter => "6",
        }
    }

    pub const fn title(self) -> &'static str {
        match self {
            Self::Select => "Select",
            Self::Tracer => "Matter",
            Self::Stir => "Stir",
            Self::Temperature => "Thermal",
            Self::Solid => "Obstacle",
            Self::Boundary => "Vent",
            Self::Emitter => "Emitter",
        }
    }

    /// Context-aware control hints reflecting active sub-mode and physics regime.
    pub const fn context_hint(
        self,
        tracer_mode: TracerBrushMode,
        solver_mode: SolverMode,
    ) -> &'static str {
        let is_comp = matches!(solver_mode, SolverMode::Compressible);
        match self {
            Self::Select => {
                "LMB select/drag any object · Ctrl+C/V/D copy · Del remove · Wheel resize"
            }
            Self::Tracer => match (is_comp, tracer_mode) {
                (false, TracerBrushMode::Fuel) => {
                    "LMB inject fuel · RMB ignite spark · Wheel radius"
                }
                _ => "LMB release smoke · RMB erase · Wheel radius",
            },
            Self::Stir => "LMB stir momentum · RMB damp flow · Wheel radius",
            Self::Temperature => {
                if is_comp {
                    "LMB pressure blast · RMB rarefaction · Wheel radius"
                } else {
                    "LMB heat gas · RMB cool gas · Wheel radius"
                }
            }
            Self::Solid => "LMB create/drag/rotate · Ctrl+D clone · RMB delete · Wheel resize",
            Self::Boundary => "LMB select or paint port · RMB erase · Wheel span",
            Self::Emitter => "LMB click passive / drag jet · Ctrl+D clone · RMB delete",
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
        rgb_u8_to_f32(self.rgb)
    }
}

pub const TRACER_SWATCHES: [TracerSwatch; 6] = [
    TracerSwatch {
        name: "Teal",
        rgb: [45, 212, 191],
    },
    TracerSwatch {
        name: "Sky",
        rgb: [56, 189, 248],
    },
    TracerSwatch {
        name: "Amber",
        rgb: [245, 185, 66],
    },
    TracerSwatch {
        name: "Rose",
        rgb: [251, 113, 133],
    },
    TracerSwatch {
        name: "Violet",
        rgb: [192, 132, 252],
    },
    TracerSwatch {
        name: "Cloud",
        rgb: [241, 245, 249],
    },
];

pub fn rgb_u8_to_f32(rgb: [u8; 3]) -> [f32; 3] {
    [
        rgb[0] as f32 / 255.0,
        rgb[1] as f32 / 255.0,
        rgb[2] as f32 / 255.0,
    ]
}

/// Smooth vivid HSV spectrum color cycling over simulation time (for Rainbow smoke & emitters).
pub fn rainbow_rgb_f32(time_sec: f32) -> [f32; 3] {
    let h = (time_sec * 0.16).rem_euclid(1.0) * 6.0;
    let s = 0.82_f32;
    let v = 0.98_f32;
    let c = v * s;
    let x = c * (1.0 - (h % 2.0 - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match h.floor() as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [r + m, g + m, b + m]
}

const EMITTER_FUEL_HEAT_RGB: [u8; 3] = [255, 175, 68];
const EMITTER_FUEL_RGB: [u8; 3] = [110, 200, 255];
const EMITTER_HEAT_RGB: [u8; 3] = [251, 113, 133];
const EMITTER_COOL_RGB: [u8; 3] = [125, 211, 252];
const EMITTER_BRUSH_NEUTRAL_RGB: [u8; 3] = [45, 212, 191];
const EMITTER_OVERLAY_NEUTRAL_RGB: [u8; 3] = [98, 234, 211];

/// Emitter overlay ring/fill palette (smoke keeps its configured color).
pub const fn emitter_overlay_rgb_u8(
    matter: MatterKind,
    thermal: ThermalMode,
    smoke_rgb: [u8; 3],
) -> [u8; 3] {
    match (matter, thermal) {
        (MatterKind::Smoke, _) => smoke_rgb,
        (MatterKind::Fuel, ThermalMode::Heat) => EMITTER_FUEL_HEAT_RGB,
        (MatterKind::Fuel, _) => EMITTER_FUEL_RGB,
        (MatterKind::None, ThermalMode::Heat) => EMITTER_HEAT_RGB,
        (MatterKind::None, ThermalMode::Cool) => EMITTER_COOL_RGB,
        (MatterKind::None, ThermalMode::Off) => EMITTER_OVERLAY_NEUTRAL_RGB,
    }
}

fn emitter_brush_rgb_u8(matter: MatterKind, thermal: ThermalMode) -> [u8; 3] {
    match (matter, thermal) {
        (MatterKind::Fuel, _) => EMITTER_FUEL_RGB,
        (MatterKind::None, ThermalMode::Heat) => EMITTER_HEAT_RGB,
        (MatterKind::None, ThermalMode::Cool) => EMITTER_COOL_RGB,
        (MatterKind::None, ThermalMode::Off) | (MatterKind::Smoke, _) => EMITTER_BRUSH_NEUTRAL_RGB,
    }
}

pub fn rainbow_rgb_u8(time_sec: f32) -> [u8; 3] {
    let f = rainbow_rgb_f32(time_sec);
    [
        (f[0] * 255.0).round() as u8,
        (f[1] * 255.0).round() as u8,
        (f[2] * 255.0).round() as u8,
    ]
}

/// Shared smoke color setting supporting preset swatches, arbitrary RGB/HSV, and dynamic Rainbow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmokeColorConfig {
    pub rgb: [u8; 3],
    pub rainbow: bool,
}

impl Default for SmokeColorConfig {
    fn default() -> Self {
        Self {
            rgb: TRACER_SWATCHES[0].rgb,
            rainbow: false,
        }
    }
}

impl SmokeColorConfig {
    pub fn resolve_rgb_f32(self, time_sec: f32) -> [f32; 3] {
        if self.rainbow {
            rainbow_rgb_f32(time_sec)
        } else {
            rgb_u8_to_f32(self.rgb)
        }
    }

    pub fn display_label(self) -> String {
        if self.rainbow {
            "Rainbow".into()
        } else if let Some(sw) = TRACER_SWATCHES.iter().find(|s| s.rgb == self.rgb) {
            sw.name.into()
        } else {
            format!("#{:02X}{:02X}{:02X}", self.rgb[0], self.rgb[1], self.rgb[2])
        }
    }
}

#[derive(Debug, Clone)]
pub struct ToolState {
    pub active: ToolKind,
    pub tracer_mode: TracerBrushMode,
    pub tracer_color: SmokeColorConfig,
    pub tracer_release: f32,
    pub tracer_radius_px: f32,
    pub stir_strength: f32,
    pub stir_radius_px: f32,
    pub temp_power: f32,
    pub temp_radius_px: f32,
    pub solid_shape: SolidShapeKind,
    pub solid_soft_landing_ms: f32,
    pub boundary_brush_kind: BoundaryKind,
    pub boundary_brush_mode: InflowMode,
    pub boundary_brush_pct: f32,
    pub boundary_brush_speed: f32,
    pub emitter_matter: MatterKind,
    pub emitter_color: SmokeColorConfig,
    pub emitter_matter_rate: f32,
    pub emitter_thermal: ThermalMode,
    pub emitter_heat_power: f32,
    pub emitter_jet_power: f32,
    pub emitter_radius_px: f32,
    pub emitter_mod_mode: EmitterModMode,
    pub emitter_mod_freq: f32,
    pub emitter_mod_phase_deg: f32,
    pub emitter_mod_duty: f32,
}

impl Default for ToolState {
    fn default() -> Self {
        Self {
            active: ToolKind::Tracer,
            tracer_mode: TracerBrushMode::Smoke,
            tracer_color: SmokeColorConfig::default(),
            tracer_release: 0.70,
            tracer_radius_px: 18.0,
            stir_strength: 0.75,
            stir_radius_px: 26.0,
            temp_power: 0.65,
            temp_radius_px: 22.0,
            solid_shape: SolidShapeKind::Circle,
            solid_soft_landing_ms: 80.0,
            boundary_brush_kind: BoundaryKind::Inflow,
            boundary_brush_mode: InflowMode::TotalPressurePlenum,
            boundary_brush_pct: 25.0,
            boundary_brush_speed: 0.85,
            emitter_matter: MatterKind::Smoke,
            emitter_color: SmokeColorConfig::default(),
            emitter_matter_rate: 0.80,
            emitter_thermal: ThermalMode::Off,
            emitter_heat_power: 1.00,
            emitter_jet_power: 0.0,
            emitter_radius_px: 16.0,
            emitter_mod_mode: EmitterModMode::Continuous,
            emitter_mod_freq: 2.0,
            emitter_mod_phase_deg: 0.0,
            emitter_mod_duty: 0.30,
        }
    }
}

impl ToolState {
    pub fn emitter_signed_heat(&self) -> f32 {
        if self.emitter_mod_mode == EmitterModMode::Acoustic {
            return self.emitter_heat_power.max(0.2);
        }
        match self.emitter_thermal {
            ThermalMode::Off => 0.0,
            ThermalMode::Heat => self.emitter_heat_power,
            ThermalMode::Cool => -self.emitter_heat_power,
        }
    }

    pub fn apply_emitter_template(
        &mut self,
        matter: MatterKind,
        thermal: ThermalMode,
        jet: f32,
        mod_mode: EmitterModMode,
    ) {
        self.emitter_matter = matter;
        self.emitter_thermal = thermal;
        self.emitter_jet_power = jet;
        self.emitter_mod_mode = mod_mode;
        if mod_mode == EmitterModMode::Acoustic {
            self.emitter_heat_power = 1.5;
            self.emitter_mod_freq = 6.5;
            self.emitter_radius_px = 14.0;
        }
    }

    pub fn active_brush_radius_px(&self) -> f32 {
        match self.active {
            ToolKind::Tracer => self.tracer_radius_px,
            ToolKind::Stir => self.stir_radius_px,
            ToolKind::Temperature => self.temp_radius_px,
            ToolKind::Emitter => self.emitter_radius_px,
            ToolKind::Select | ToolKind::Solid | ToolKind::Boundary => 24.0,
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
            ToolKind::Select | ToolKind::Solid => {}
            ToolKind::Boundary => {
                self.boundary_brush_pct =
                    (self.boundary_brush_pct + delta_steps * 5.0).clamp(5.0, 100.0);
            }
        }
    }

    pub fn accent_rgb_f32(&self, rmb_down: bool, time_sec: f32) -> [f32; 3] {
        match self.active {
            ToolKind::Select => [226.0 / 255.0, 232.0 / 255.0, 240.0 / 255.0],
            ToolKind::Tracer => match self.tracer_mode {
                TracerBrushMode::Smoke => self.tracer_color.resolve_rgb_f32(time_sec),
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
                    [45.0 / 255.0, 212.0 / 255.0, 191.0 / 255.0]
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
            ToolKind::Boundary => [45.0 / 255.0, 212.0 / 255.0, 191.0 / 255.0],
            ToolKind::Emitter => {
                if self.emitter_mod_mode == EmitterModMode::Acoustic {
                    [56.0 / 255.0, 189.0 / 255.0, 248.0 / 255.0]
                } else {
                    match (self.emitter_matter, self.emitter_thermal) {
                        (MatterKind::Smoke, _) => self.emitter_color.resolve_rgb_f32(time_sec),
                        (matter, thermal) => rgb_u8_to_f32(emitter_brush_rgb_u8(matter, thermal)),
                    }
                }
            }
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

    #[test]
    fn emitter_overlay_and_brush_palettes_keep_distinct_contracts() {
        assert_eq!(
            emitter_overlay_rgb_u8(MatterKind::Fuel, ThermalMode::Heat, [0; 3]),
            [255, 175, 68]
        );
        assert_eq!(
            emitter_overlay_rgb_u8(MatterKind::None, ThermalMode::Off, [0; 3]),
            [98, 234, 211]
        );
        let mut tool = ToolState {
            active: ToolKind::Emitter,
            emitter_matter: MatterKind::Fuel,
            emitter_thermal: ThermalMode::Heat,
            ..Default::default()
        };
        assert_eq!(
            tool.accent_rgb_f32(false, 0.0),
            rgb_u8_to_f32([110, 200, 255])
        );
        tool.emitter_matter = MatterKind::None;
        tool.emitter_thermal = ThermalMode::Off;
        assert_eq!(
            tool.accent_rgb_f32(false, 0.0),
            rgb_u8_to_f32([45, 212, 191])
        );
    }

    #[test]
    fn rainbow_cycles_smoothly_in_unit_rgb_range() {
        let c0 = rainbow_rgb_f32(0.0);
        let c1 = rainbow_rgb_f32(2.0);
        for c in [c0, c1] {
            assert!(c.iter().all(|&v| (0.0..=1.0).contains(&v)));
        }
        let diff = (c0[0] - c1[0]).abs() + (c0[1] - c1[1]).abs() + (c0[2] - c1[2]).abs();
        assert!(diff > 0.3, "rainbow must change hue over time");
    }
}
