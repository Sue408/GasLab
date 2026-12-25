use crate::config::{CanvasStyle, PivStyle, PressureSolverKind, SolverMode, ToneMapKind};
use crate::fluid::boundary::{BoundaryKind, InflowMode};
use crate::fluid::emitter::{EmitterModMode, MatterKind, ThermalMode};
use crate::fluid::solid::SolidMotion;
use crate::presets::PresetId;
use crate::tool::{SmokeColorConfig, SolidShapeKind, ToolKind, TracerBrushMode};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorScheme {
    #[default]
    Charcoal,
    PureBlack,
    Slate,
}

impl ColorScheme {
    pub const ALL: [Self; 3] = [Self::Charcoal, Self::PureBlack, Self::Slate];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Charcoal => "Charcoal",
            Self::PureBlack => "Pure Black",
            Self::Slate => "Slate",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RightTab {
    #[default]
    Lenses,
    Physics,
    Display,
}

#[derive(Debug, Clone)]
pub struct UiState {
    pub color_scheme: ColorScheme,
    pub left_open: bool,
    pub right_open: bool,
    pub right_tab: RightTab,
    pub presets_open: bool,
    pub regime_menu_open: bool,
    pub clear_menu_open: bool,
    pub save_prompt_open: bool,
    pub save_prompt_focus_pending: bool,
    pub save_name_buf: String,
    pub note_open: bool,
    pub clean_view: bool,
    pub toast_msg: Option<String>,
    pub toast_ttl: f32,
    pub f16_available: bool,
    pub approx_open: bool,
}

impl UiState {
    pub const fn any_popover_open(&self) -> bool {
        self.presets_open || self.regime_menu_open || self.clear_menu_open
    }

    pub fn close_popovers(&mut self) {
        self.presets_open = false;
        self.regime_menu_open = false;
        self.clear_menu_open = false;
        self.save_prompt_open = false;
        self.save_prompt_focus_pending = false;
    }

    pub fn show_toast(&mut self, msg: impl Into<String>) {
        self.toast_msg = Some(msg.into());
        self.toast_ttl = 2.6;
    }

    pub fn tick_toast(&mut self, dt: f32) {
        if self.toast_ttl > 0.0 {
            self.toast_ttl = (self.toast_ttl - dt).max(0.0);
            if self.toast_ttl <= 0.0 {
                self.toast_msg = None;
            }
        }
    }
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            color_scheme: ColorScheme::Charcoal,
            left_open: true,
            right_open: true,
            right_tab: RightTab::Lenses,
            presets_open: false,
            regime_menu_open: false,
            clear_menu_open: false,
            save_prompt_open: false,
            save_prompt_focus_pending: false,
            save_name_buf: String::new(),
            note_open: true,
            clean_view: false,
            toast_msg: None,
            toast_ttl: 0.0,
            f16_available: false,
            approx_open: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum SimAction {
    SetDomainLength(f32),
    SetViscosity(f32),
    SetBuoyancy(f32),
    SetTempRelax(f32),
    SetVorticity(f32),
    SetVelGrid(u32),
    SetTracerGrid(u32),
    SetPressureSolver(PressureSolverKind),
    SetRefractionPct(f32),
    SetBloom(f32),
    SetToneMap(ToneMapKind),
    SetCanvasStyle(CanvasStyle),
    SetLicStrength(f32),
    SetLicAllViews(bool),
    SetPivEnabled(bool),
    SetPivCountK(u32),
    SetPivTrail(f32),
    SetPivInertia(f32),
    SetPivStyle(PivStyle),
    SetGiEnabled(bool),
    SetGiChamberLight(f32),
    SetGiShadowDepth(f32),
    SetGiFireGain(f32),
    SetApproxTracerSinglePass(bool),
    SetApproxTracerOncePerFrame(bool),
    SetApproxHdrHalfRes(bool),
    SetApproxVisualF16(bool),
}

#[derive(Debug, Clone, Copy)]
pub enum ToolAction {
    SetTracerMode(TracerBrushMode),
    SetTracerColor(SmokeColorConfig),
    SetTracerRelease(f32),
    SetTracerRadiusPx(f32),
    SetStirStrength(f32),
    SetStirRadiusPx(f32),
    SetTempPower(f32),
    SetTempRadiusPx(f32),
    SetSolidShape(SolidShapeKind),
    SetSolidSoftLandingMs(f32),
    SetBoundaryBrushKind(BoundaryKind),
    SetBoundaryBrushPct(f32),
    SetBoundaryBrushMode(InflowMode),
    SetBoundaryBrushSpeed(f32),
    ApplyEmitterTemplate {
        matter: MatterKind,
        thermal: ThermalMode,
        jet: f32,
        mod_mode: EmitterModMode,
    },
    SetEmitterMatter(MatterKind),
    SetEmitterColor(SmokeColorConfig),
    SetEmitterMatterRate(f32),
    SetEmitterThermal(ThermalMode),
    SetEmitterHeatPower(f32),
    SetEmitterJetPower(f32),
    SetEmitterRadiusPx(f32),
    SetEmitterModMode(EmitterModMode),
    SetEmitterModFreq(f32),
    SetEmitterModPhaseDeg(f32),
    SetEmitterModDuty(f32),
}

#[derive(Debug, Clone)]
pub enum SceneAction {
    SetSolidRadius {
        idx: usize,
        radius: f32,
    },
    SetSolidHalfExtents {
        idx: usize,
        half_w: f32,
        half_h: f32,
    },
    SetSolidAngleDeg {
        idx: usize,
        angle_deg: f32,
    },
    SetSolidMotion {
        idx: usize,
        motion: SolidMotion,
    },
    SetSolidDensity {
        idx: usize,
        density_ratio: f32,
    },
    DeleteSolid(usize),
    SetBoundarySpan {
        idx: usize,
        pos_pct: f32,
        width_pct: f32,
    },
    SetBoundaryInflowMode {
        idx: usize,
        mode: InflowMode,
    },
    SetBoundarySpeed {
        idx: usize,
        speed: f32,
    },
    ToggleBoundaryKind(usize),
    DeleteBoundary(usize),
    ResetBoundaryPorts,
    ApplyWindTunnelBoundary,
    ApplyOpenTopBoundary,
    SetEmitterMatter {
        idx: usize,
        matter: MatterKind,
    },
    SetEmitterColor {
        idx: usize,
        color: SmokeColorConfig,
        oklab: [f32; 3],
    },
    SetEmitterMatterRate {
        idx: usize,
        rate: f32,
    },
    SetEmitterThermalMode {
        idx: usize,
        mode: ThermalMode,
    },
    SetEmitterSignedHeat {
        idx: usize,
        signed_heat: f32,
    },
    SetEmitterModMode {
        idx: usize,
        mode: EmitterModMode,
    },
    SetEmitterModFreq {
        idx: usize,
        freq: f32,
    },
    SetEmitterModPhaseDeg {
        idx: usize,
        phase_deg: f32,
    },
    SetEmitterModDuty {
        idx: usize,
        duty: f32,
    },
    SetEmitterJetPower {
        idx: usize,
        jet: f32,
    },
    SetEmitterAngleDeg {
        idx: usize,
        angle_deg: f32,
    },
    SetEmitterRadiusUv {
        idx: usize,
        radius_uv: f32,
    },
    DeleteEmitter(usize),
}

#[derive(Debug, Clone)]
pub enum UiAction {
    SwapDiagSlot(usize),
    RestoreTracer,
    ClearAllFields,
    ClearTracer,
    ClearFlow,
    ClearTemperature,
    ClearSolids,
    ResetBoundaries,
    ClearEmitters,
    ResetCurrentScene,
    TogglePause,
    SetColorScheme(ColorScheme),
    ToggleLeftPane,
    ToggleRightPane,
    SetRightTab(RightTab),
    TogglePhysicsTab,
    TogglePresetsMenu,
    ToggleRegimeMenu,
    SetSolverMode(SolverMode),
    ClosePopovers,
    ToggleClearMenu,
    ToggleNote,
    ToggleCleanView,
    ToggleApproxSection,
    LoadPreset(PresetId),
    LoadSavedProject(usize),
    DeleteSavedProject(usize),
    NewBlankProject(SolverMode),
    OpenSavePrompt,
    SaveProjectAs(String),
    Undo,
    Redo,
    CopySelection,
    PasteClipboard,
    DuplicateSelection,
    ClearSelection,
    SelectTool(ToolKind),
    CloseSavePrompt,
    Sim(SimAction),
    Tool(ToolAction),
    Scene(SceneAction),
}
