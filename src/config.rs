use serde::{Deserialize, Serialize};

pub const FIXED_DT: f32 = 1.0 / 120.0;
pub const MAX_SUBSTEPS: u32 = 8;
pub const DEFAULT_WINDOW_WIDTH: f64 = 1240.0;
pub const DEFAULT_WINDOW_HEIGHT: f64 = 880.0;
pub const MIN_WINDOW_WIDTH: f64 = 640.0;
pub const MIN_WINDOW_HEIGHT: f64 = 520.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum ViewKind {
    Tracer = 0,
    Velocity = 1,
    Pressure = 2,
    Vorticity = 3,
    Temperature = 4,
}

impl ViewKind {
    pub const fn badge_label_for(self, mode: SolverMode) -> &'static str {
        match (mode, self) {
            (SolverMode::Compressible, Self::Tracer) => "SCHLIEREN + TRACER",
            (SolverMode::Compressible, Self::Velocity) => "MACH VIEW",
            (SolverMode::Compressible, Self::Vorticity) => "SCHLIEREN VIEW",
            (_, Self::Tracer) => "TRACER VIEW",
            (_, Self::Velocity) => "VELOCITY VIEW",
            (_, Self::Pressure) => "PRESSURE VIEW",
            (_, Self::Vorticity) => "VORTICITY VIEW",
            (_, Self::Temperature) => "TEMPERATURE VIEW",
        }
    }

    pub const fn card_name_for(self, mode: SolverMode) -> &'static str {
        match (mode, self) {
            (SolverMode::Compressible, Self::Velocity) => "Mach",
            (SolverMode::Compressible, Self::Vorticity) => "Schlieren",
            (_, Self::Tracer) => "Tracer",
            (_, Self::Velocity) => "Velocity",
            (_, Self::Pressure) => "Pressure",
            (_, Self::Vorticity) => "Vorticity",
            (_, Self::Temperature) => "Temperature",
        }
    }

    pub const fn card_index(self) -> &'static str {
        match self {
            Self::Tracer => "00",
            Self::Velocity => "01",
            Self::Pressure => "02",
            Self::Vorticity => "03",
            Self::Temperature => "04",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewLayoutState {
    pub main: ViewKind,
    pub diag_slots: [ViewKind; 4],
}

impl Default for ViewLayoutState {
    fn default() -> Self {
        Self {
            main: ViewKind::Tracer,
            diag_slots: [
                ViewKind::Velocity,
                ViewKind::Pressure,
                ViewKind::Vorticity,
                ViewKind::Temperature,
            ],
        }
    }
}

impl ViewLayoutState {
    pub fn swap_with_main(&mut self, slot: usize) {
        if slot < self.diag_slots.len() {
            std::mem::swap(&mut self.main, &mut self.diag_slots[slot]);
        }
    }

    pub fn restore_tracer(&mut self) {
        if self.main == ViewKind::Tracer {
            return;
        }
        if let Some(slot) = self.diag_slots.iter().position(|&v| v == ViewKind::Tracer) {
            self.swap_with_main(slot);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolverMode {
    Incompressible,
    Compressible,
}

impl SolverMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Incompressible => "Incompressible",
            Self::Compressible => "Supersonic",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PressureSolverKind {
    Rbgs,
    Multigrid,
}

impl PressureSolverKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Rbgs => "RBGS",
            Self::Multigrid => "Multigrid",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToneMapKind {
    Agx,
    Filmic,
    Linear,
}

impl ToneMapKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Agx => "AgX",
            Self::Filmic => "Filmic",
            Self::Linear => "Linear",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CanvasStyle {
    #[default]
    Darkroom,
    Publication,
    WindTunnel,
    SoapFilm,
    Thermal,
}

impl CanvasStyle {
    pub const ALL: [Self; 5] = [
        Self::Darkroom,
        Self::Publication,
        Self::WindTunnel,
        Self::SoapFilm,
        Self::Thermal,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Darkroom => "Darkroom",
            Self::Publication => "Publication",
            Self::WindTunnel => "Wind Tunnel",
            Self::SoapFilm => "Soap Film",
            Self::Thermal => "Thermal",
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            Self::Darkroom => "Darkroom laser sheet, glowing OKLab smoke & semantic CFD hues.",
            Self::Publication => {
                "Warm lab paper, Beer-Lambert ink & ParaView Viridis / Cool-to-Warm."
            }
            Self::WindTunnel => {
                "Slate wind-tunnel chamber, Turbo speed map & engineering CFD hues."
            }
            Self::SoapFilm => {
                "Pure darkbox thin-film interference (n = 1.333) & optical dark hues."
            }
            Self::Thermal => "Obsidian combustion chamber, Inferno thermal scale & vivid glow.",
        }
    }

    pub const fn is_light(self) -> bool {
        matches!(self, Self::Publication)
    }

    /// Publication skips the HDR/Bloom pass; the Bloom slider is inert for that style.
    pub const fn supports_bloom(self) -> bool {
        !matches!(self, Self::Publication)
    }

    pub const fn from_gpu_id(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::Darkroom),
            1 => Some(Self::Publication),
            2 => Some(Self::WindTunnel),
            3 => Some(Self::SoapFilm),
            4 => Some(Self::Thermal),
            _ => None,
        }
    }

    /// 4 representative RGB preview stops `[bg, low, mid, high]` for the Display style selector.
    pub const fn swatch_stops(self) -> [[u8; 3]; 4] {
        match self {
            Self::Darkroom => [[12, 22, 34], [52, 162, 232], [220, 56, 68], [250, 224, 78]],
            Self::Publication => [[248, 246, 240], [68, 1, 84], [33, 145, 140], [253, 231, 37]],
            Self::WindTunnel => [[24, 34, 48], [48, 18, 59], [40, 188, 235], [251, 126, 33]],
            Self::SoapFilm => [[10, 12, 18], [88, 118, 246], [56, 232, 206], [248, 198, 92]],
            Self::Thermal => [[14, 8, 22], [120, 28, 109], [237, 105, 37], [252, 255, 164]],
        }
    }

    pub const fn gpu_id(self) -> u32 {
        match self {
            Self::Darkroom => 0,
            Self::Publication => 1,
            Self::WindTunnel => 2,
            Self::SoapFilm => 3,
            Self::Thermal => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PivStyle {
    #[default]
    Laser,
    Speed,
    Spectral,
}

impl PivStyle {
    pub const ALL: [Self; 3] = [Self::Laser, Self::Speed, Self::Spectral];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Laser => "Laser",
            Self::Speed => "Speed",
            Self::Spectral => "Spectral",
        }
    }

    pub const fn gpu_id(self) -> u32 {
        match self {
            Self::Laser => 0,
            Self::Speed => 1,
            Self::Spectral => 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SimConfig {
    pub paused: bool,
    pub solver_mode: SolverMode,
    pub vel_grid: u32,
    pub tracer_grid: u32,
    pub pressure_solver: PressureSolverKind,
    pub buoyancy: f32,
    pub temp_relax: f32,
    pub vorticity: f32,
    pub viscosity: f32,
    pub refraction_pct: f32,
    pub bloom: f32,
    pub tone_map: ToneMapKind,
    pub canvas_style: CanvasStyle,
    pub lic_strength: f32,
    pub lic_all_views: bool,
    pub piv_enabled: bool,
    pub piv_count_k: u32,
    pub piv_trail: f32,
    pub piv_inertia: f32,
    pub piv_style: PivStyle,
    pub gi_enabled: bool,
    pub gi_chamber_light: f32,
    pub gi_shadow_depth: f32,
    pub gi_fire_gain: f32,
    pub approx_tracer_single_pass: bool,
    pub approx_visual_f16: bool,
    pub approx_tracer_once_per_frame: bool,
    pub approx_hdr_half_res: bool,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            paused: false,
            solver_mode: SolverMode::Incompressible,
            vel_grid: 512,
            tracer_grid: 1024,
            pressure_solver: PressureSolverKind::Multigrid,
            buoyancy: 1.7,
            temp_relax: 0.15,
            vorticity: 0.60,
            viscosity: 0.0,
            refraction_pct: 45.0,
            bloom: 0.20,
            tone_map: ToneMapKind::Agx,
            canvas_style: CanvasStyle::Darkroom,
            lic_strength: 0.0,
            lic_all_views: false,
            piv_enabled: false,
            piv_count_k: 64,
            piv_trail: 0.64,
            piv_inertia: 0.0,
            piv_style: PivStyle::Laser,
            gi_enabled: true,
            gi_chamber_light: 0.65,
            gi_shadow_depth: 0.72,
            gi_fire_gain: 1.0,
            approx_tracer_single_pass: false,
            approx_visual_f16: false,
            approx_tracer_once_per_frame: false,
            approx_hdr_half_res: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn view_swap_preserves_uniqueness_and_restores_tracer() {
        let mut views = ViewLayoutState::default();
        views.swap_with_main(2);
        assert_eq!(views.main, ViewKind::Vorticity);
        assert_eq!(views.diag_slots[2], ViewKind::Tracer);

        let all: HashSet<ViewKind> = std::iter::once(views.main)
            .chain(views.diag_slots)
            .collect();
        assert_eq!(all.len(), 5);

        views.restore_tracer();
        assert_eq!(views.main, ViewKind::Tracer);
        assert_eq!(views.diag_slots[2], ViewKind::Vorticity);
    }

    #[test]
    fn fixed_dt_and_substeps_cover_4x_at_60fps() {
        let substeps_for_4x = ((4.0 / 60.0) / FIXED_DT).ceil() as u32;
        assert!(MAX_SUBSTEPS >= substeps_for_4x);
    }
}
