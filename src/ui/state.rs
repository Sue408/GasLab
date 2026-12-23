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
pub enum RightTab {
    #[default]
    Lenses,
    Tune,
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

#[derive(Debug, Clone, Copy)]
pub struct UiState {
    pub theme: UiTheme,
    pub chamber_mode: ChamberOpticalMode,
    pub left_open: bool,
    pub right_open: bool,
    pub right_tab: RightTab,
    pub presets_open: bool,
    pub clear_menu_open: bool,
}

impl UiState {
    pub const fn any_popover_open(&self) -> bool {
        self.presets_open || self.clear_menu_open
    }

    pub fn close_popovers(&mut self) {
        self.presets_open = false;
        self.clear_menu_open = false;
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
            clear_menu_open: false,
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
    ClosePopovers,
    ToggleClearMenu,
    LoadPreset(PresetId),
    SelectTool(ToolKind),
}
