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

#[derive(Debug, Clone, Copy)]
pub struct UiState {
    pub theme: UiTheme,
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
