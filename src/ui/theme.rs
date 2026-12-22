use egui::{Color32, CornerRadius, Stroke, Style, Visuals};

pub const BG_SURFACE: Color32 = Color32::from_rgba_unmultiplied_const(16, 22, 31, 208);
pub const BG_CARD: Color32 = Color32::from_rgba_unmultiplied_const(12, 18, 26, 214);
pub const BG_DRAWER: Color32 = Color32::from_rgba_unmultiplied_const(13, 19, 28, 242);
pub const BG_PILL: Color32 = Color32::from_rgba_unmultiplied_const(11, 16, 24, 192);
pub const BG_BUTTON: Color32 = Color32::from_rgba_unmultiplied_const(17, 24, 34, 184);
pub const BG_BUTTON_ACTIVE: Color32 = Color32::from_rgba_unmultiplied_const(36, 48, 64, 225);
pub const BG_SEGMENT: Color32 = Color32::from_rgba_unmultiplied_const(8, 12, 18, 185);
pub const SCRIM: Color32 = Color32::from_rgba_unmultiplied_const(2, 5, 9, 130);

pub const LINE: Color32 = Color32::from_rgba_unmultiplied_const(255, 255, 255, 24);
pub const LINE_STRONG: Color32 = Color32::from_rgba_unmultiplied_const(255, 255, 255, 44);
pub const TEXT: Color32 = Color32::from_rgb(231, 238, 247);
pub const MUTED: Color32 = Color32::from_rgb(139, 153, 171);
pub const FAINT: Color32 = Color32::from_rgb(94, 107, 124);

pub const ACCENT: Color32 = Color32::from_rgb(98, 234, 211);
pub const ACCENT_TEXT: Color32 = Color32::from_rgb(7, 32, 28);
pub const ACCENT_DIM: Color32 = Color32::from_rgba_unmultiplied_const(98, 234, 211, 36);
pub const ACCENT_STROKE: Color32 = Color32::from_rgba_unmultiplied_const(98, 234, 211, 84);

pub fn apply_theme(ctx: &egui::Context) {
    let mut style = Style::default();
    let mut visuals = Visuals::dark();

    visuals.override_text_color = Some(TEXT);
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.window_fill = BG_CARD;
    visuals.window_stroke = Stroke::new(1.0, LINE_STRONG);
    visuals.window_corner_radius = CornerRadius::same(14);
    visuals.extreme_bg_color = BG_SEGMENT;
    visuals.selection.bg_fill = ACCENT_DIM;
    visuals.selection.stroke = Stroke::new(1.0, ACCENT);

    visuals.widgets.noninteractive.bg_fill = BG_PILL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, LINE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, MUTED);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(8);

    visuals.widgets.inactive.bg_fill = BG_BUTTON;
    visuals.widgets.inactive.weak_bg_fill = BG_BUTTON;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, LINE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, MUTED);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(8);

    visuals.widgets.hovered.bg_fill = BG_BUTTON_ACTIVE;
    visuals.widgets.hovered.weak_bg_fill = BG_BUTTON_ACTIVE;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, LINE_STRONG);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(8);

    visuals.widgets.active.bg_fill = ACCENT_DIM;
    visuals.widgets.active.weak_bg_fill = ACCENT_DIM;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT_STROKE);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, TEXT);
    visuals.widgets.active.corner_radius = CornerRadius::same(8);

    style.visuals = visuals;
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.slider_width = 196.0;
    ctx.set_theme(egui::Theme::Dark);
    ctx.set_style_of(egui::Theme::Dark, style);
}
