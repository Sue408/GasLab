use crate::config::SolverMode;
use crate::presets::PresetId;
use crate::tool::ToolKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UiTheme {
    #[default]
    Light,
    Dark,
}

impl UiTheme {
    pub fn toggle(&mut self) {
        *self = match self {
            Self::Light => Self::Dark,
            Self::Dark => Self::Light,
        };
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Light => "Light",
            Self::Dark => "Dark",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChamberOpticalMode {
    #[default]
    Daylight,
    Darkroom,
}

impl ChamberOpticalMode {
    pub const fn from_theme(theme: UiTheme) -> Self {
        match theme {
            UiTheme::Light => Self::Daylight,
            UiTheme::Dark => Self::Darkroom,
        }
    }

    pub const fn is_light(self) -> bool {
        matches!(self, Self::Daylight)
    }

    pub fn toggle(&mut self) {
        *self = match self {
            Self::Daylight => Self::Darkroom,
            Self::Darkroom => Self::Daylight,
        };
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Daylight => "Paper",
            Self::Darkroom => "Darkroom",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RightTab {
    #[default]
    Lenses,
    Tune,
}

#[derive(Debug, Clone)]
pub struct UiState {
    pub theme: UiTheme,
    pub chamber_mode: ChamberOpticalMode,
    pub left_open: bool,
    pub right_open: bool,
    pub right_tab: RightTab,
    pub presets_open: bool,
    pub regime_menu_open: bool,
    pub clear_menu_open: bool,
    pub note_open: bool,
    pub toast_msg: Option<String>,
    pub toast_ttl: f32,
}

impl UiState {
    pub const fn any_popover_open(&self) -> bool {
        self.presets_open || self.regime_menu_open || self.clear_menu_open
    }

    pub fn close_popovers(&mut self) {
        self.presets_open = false;
        self.regime_menu_open = false;
        self.clear_menu_open = false;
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
            theme: UiTheme::Light,
            chamber_mode: ChamberOpticalMode::Daylight,
            left_open: true,
            right_open: true,
            right_tab: RightTab::Lenses,
            presets_open: false,
            regime_menu_open: false,
            clear_menu_open: false,
            note_open: true,
            toast_msg: None,
            toast_ttl: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum UiAction {
    SwapDiagSlot(usize),
    RestoreTracer,
    ClearTracer,
    ClearFlow,
    ClearTemperature,
    ClearSolids,
    ResetBoundaries,
    ClearEmitters,
    ResetCurrentScene,
    TogglePause,
    ToggleTheme,
    ToggleChamberMode,
    ToggleLeftPane,
    ToggleRightPane,
    SetRightTab(RightTab),
    ToggleTuneTab,
    TogglePresetsMenu,
    ToggleRegimeMenu,
    SetSolverMode(SolverMode),
    ClosePopovers,
    ToggleClearMenu,
    ToggleNote,
    LoadPreset(PresetId),
    LoadSavedProject(usize),
    DeleteSavedProject(usize),
    NewBlankProject(SolverMode),
    SaveCurrentProject,
    Undo,
    Redo,
    SelectTool(ToolKind),
}
