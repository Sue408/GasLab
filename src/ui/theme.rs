use std::path::Path;
use std::sync::Arc;

use egui::{Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Stroke, Style, Visuals};

use crate::ui::state::UiTheme;

#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub canvas_bg: Color32,
    pub pane: Color32,
    pub pane_alt: Color32,
    pub hover: Color32,
    pub dock: Color32,
    pub hairline: Color32,
    pub hairline_strong: Color32,
    pub text: Color32,
    pub muted: Color32,
    pub faint: Color32,
    pub accent: Color32,
    pub accent_soft: Color32,
    pub accent_stroke: Color32,
    pub mach: Color32,
    pub mach_soft: Color32,
    pub mach_stroke: Color32,
    pub scrub_track: Color32,
    pub scrub_fill: Color32,
    pub danger: Color32,
    pub danger_soft: Color32,
    pub overlay_bg: Color32,
    pub overlay_text: Color32,
    pub overlay_stroke: Color32,
}

impl Palette {
    pub const LIGHT: Self = Self {
        canvas_bg: Color32::from_rgb(239, 238, 233),
        pane: Color32::from_rgb(248, 247, 244),
        pane_alt: Color32::from_rgb(240, 238, 232),
        hover: Color32::from_rgb(231, 229, 222),
        dock: Color32::from_rgba_unmultiplied_const(255, 255, 255, 244),
        hairline: Color32::from_rgba_unmultiplied_const(24, 24, 27, 28),
        hairline_strong: Color32::from_rgba_unmultiplied_const(24, 24, 27, 56),
        text: Color32::from_rgb(24, 24, 27),
        muted: Color32::from_rgb(82, 82, 91),
        faint: Color32::from_rgb(113, 113, 122),
        accent: Color32::from_rgb(15, 118, 110),
        accent_soft: Color32::from_rgba_unmultiplied_const(15, 118, 110, 28),
        accent_stroke: Color32::from_rgba_unmultiplied_const(15, 118, 110, 92),
        mach: Color32::from_rgb(180, 83, 9),
        mach_soft: Color32::from_rgba_unmultiplied_const(180, 83, 9, 30),
        mach_stroke: Color32::from_rgba_unmultiplied_const(180, 83, 9, 98),
        scrub_track: Color32::from_rgba_unmultiplied_const(24, 24, 27, 16),
        scrub_fill: Color32::from_rgba_unmultiplied_const(15, 118, 110, 42),
        danger: Color32::from_rgb(220, 38, 38),
        danger_soft: Color32::from_rgba_unmultiplied_const(220, 38, 38, 20),
        overlay_bg: Color32::from_rgba_unmultiplied_const(16, 18, 22, 196),
        overlay_text: Color32::from_rgb(244, 244, 245),
        overlay_stroke: Color32::from_rgba_unmultiplied_const(255, 255, 255, 42),
    };

    pub const DARK: Self = Self {
        canvas_bg: Color32::from_rgb(12, 13, 15),
        pane: Color32::from_rgb(20, 22, 25),
        pane_alt: Color32::from_rgb(26, 29, 33),
        hover: Color32::from_rgb(35, 39, 45),
        dock: Color32::from_rgba_unmultiplied_const(26, 29, 34, 244),
        hairline: Color32::from_rgba_unmultiplied_const(255, 255, 255, 22),
        hairline_strong: Color32::from_rgba_unmultiplied_const(255, 255, 255, 48),
        text: Color32::from_rgb(241, 243, 245),
        muted: Color32::from_rgb(156, 163, 175),
        faint: Color32::from_rgb(107, 114, 128),
        accent: Color32::from_rgb(94, 234, 212),
        accent_soft: Color32::from_rgba_unmultiplied_const(94, 234, 212, 32),
        accent_stroke: Color32::from_rgba_unmultiplied_const(94, 234, 212, 96),
        mach: Color32::from_rgb(245, 185, 66),
        mach_soft: Color32::from_rgba_unmultiplied_const(245, 185, 66, 36),
        mach_stroke: Color32::from_rgba_unmultiplied_const(245, 185, 66, 112),
        scrub_track: Color32::from_rgba_unmultiplied_const(255, 255, 255, 15),
        scrub_fill: Color32::from_rgba_unmultiplied_const(94, 234, 212, 46),
        danger: Color32::from_rgb(251, 113, 133),
        danger_soft: Color32::from_rgba_unmultiplied_const(251, 113, 133, 24),
        overlay_bg: Color32::from_rgba_unmultiplied_const(14, 16, 20, 198),
        overlay_text: Color32::from_rgb(244, 244, 245),
        overlay_stroke: Color32::from_rgba_unmultiplied_const(255, 255, 255, 44),
    };

    pub const fn for_theme(theme: UiTheme) -> Self {
        match theme {
            UiTheme::Light => Self::LIGHT,
            UiTheme::Dark => Self::DARK,
        }
    }

    pub fn clear_color_wgpu(self) -> wgpu::Color {
        let to_lin = |c: u8| {
            let s = c as f64 / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        };
        wgpu::Color {
            r: to_lin(self.canvas_bg.r()),
            g: to_lin(self.canvas_bg.g()),
            b: to_lin(self.canvas_bg.b()),
            a: 1.0,
        }
    }
}

fn try_load_first_font(paths: &[&str]) -> Option<Arc<FontData>> {
    for p in paths {
        if Path::new(p).exists()
            && let Ok(bytes) = std::fs::read(p)
        {
            return Some(Arc::new(FontData::from_owned(bytes)));
        }
    }
    None
}

pub fn configure_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let prop_candidates = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/inter/Inter-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ];
    let mono_candidates = [
        r"C:\Windows\Fonts\CascadiaMono.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ];

    if let Some(prop) = try_load_first_font(&prop_candidates) {
        fonts.font_data.insert("gaslab_sans".to_owned(), prop);
        if let Some(fam) = fonts.families.get_mut(&FontFamily::Proportional) {
            fam.insert(0, "gaslab_sans".to_owned());
        }
    }
    if let Some(mono) = try_load_first_font(&mono_candidates) {
        fonts.font_data.insert("gaslab_mono".to_owned(), mono);
        if let Some(fam) = fonts.families.get_mut(&FontFamily::Monospace) {
            fam.insert(0, "gaslab_mono".to_owned());
        }
    }
    ctx.set_fonts(fonts);
}

pub fn apply_theme(ctx: &egui::Context, theme: UiTheme) {
    let pal = Palette::for_theme(theme);
    let mut style = Style::default();
    let mut visuals = match theme {
        UiTheme::Light => Visuals::light(),
        UiTheme::Dark => Visuals::dark(),
    };

    visuals.override_text_color = Some(pal.text);
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.window_fill = pal.pane;
    visuals.window_stroke = Stroke::new(1.0, pal.hairline_strong);
    visuals.window_corner_radius = CornerRadius::same(8);
    visuals.extreme_bg_color = pal.pane_alt;
    visuals.selection.bg_fill = pal.accent_soft;
    visuals.selection.stroke = Stroke::new(1.0, pal.accent);

    visuals.widgets.noninteractive.bg_fill = pal.pane_alt;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, pal.hairline);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, pal.muted);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(4);

    visuals.widgets.inactive.bg_fill = Color32::TRANSPARENT;
    visuals.widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, pal.hairline);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, pal.muted);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(4);

    visuals.widgets.hovered.bg_fill = pal.hover;
    visuals.widgets.hovered.weak_bg_fill = pal.hover;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, pal.hairline_strong);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, pal.text);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(4);

    visuals.widgets.active.bg_fill = pal.accent_soft;
    visuals.widgets.active.weak_bg_fill = pal.accent_soft;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, pal.accent_stroke);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, pal.text);
    visuals.widgets.active.corner_radius = CornerRadius::same(4);

    style.visuals = visuals;
    style.spacing.item_spacing = egui::vec2(6.0, 6.0);

    let egui_theme = match theme {
        UiTheme::Light => egui::Theme::Light,
        UiTheme::Dark => egui::Theme::Dark,
    };
    ctx.set_theme(egui_theme);
    ctx.set_style_of(egui_theme, style);
}
