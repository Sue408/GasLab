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
