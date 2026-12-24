use std::path::Path;
use std::sync::Arc;

use egui::{
    Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Shadow, Stroke, Style,
    Visuals,
};

use crate::ui::state::ColorScheme;

pub const FONT_SEMIBOLD: &str = "semibold";

pub fn font_semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(Arc::from(FONT_SEMIBOLD)))
}

#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub canvas_bg: Color32,
    pub pane: Color32,
    pub surface: Color32,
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
    /// Neutral CFD dark charcoal workbench (#232323 stage, #2B2B2B panes, #333333 controls).
    pub const CHARCOAL: Self = Self {
        canvas_bg: Color32::from_rgb(35, 35, 35),
        pane: Color32::from_rgb(43, 43, 43),
        surface: Color32::from_rgb(51, 51, 51),
        pane_alt: Color32::from_rgb(58, 58, 58),
        hover: Color32::from_rgb(68, 68, 68),
        dock: Color32::from_rgb(37, 37, 37),
        hairline: Color32::from_rgba_unmultiplied_const(255, 255, 255, 20),
        hairline_strong: Color32::from_rgba_unmultiplied_const(255, 255, 255, 42),
        text: Color32::from_rgb(236, 236, 236),
        muted: Color32::from_rgb(176, 176, 176),
        faint: Color32::from_rgb(128, 128, 128),
        accent: Color32::from_rgb(45, 212, 191),
        accent_soft: Color32::from_rgba_unmultiplied_const(45, 212, 191, 32),
        accent_stroke: Color32::from_rgba_unmultiplied_const(45, 212, 191, 112),
        mach: Color32::from_rgb(245, 185, 66),
        mach_soft: Color32::from_rgba_unmultiplied_const(245, 185, 66, 34),
        mach_stroke: Color32::from_rgba_unmultiplied_const(245, 185, 66, 116),
        scrub_track: Color32::from_rgba_unmultiplied_const(255, 255, 255, 14),
        scrub_fill: Color32::from_rgba_unmultiplied_const(45, 212, 191, 46),
        danger: Color32::from_rgb(248, 113, 113),
        danger_soft: Color32::from_rgba_unmultiplied_const(248, 113, 113, 28),
        overlay_bg: Color32::from_rgba_unmultiplied_const(24, 24, 24, 214),
        overlay_text: Color32::from_rgb(238, 238, 238),
        overlay_stroke: Color32::from_rgba_unmultiplied_const(255, 255, 255, 36),
    };

    /// Pure-black high-contrast CFD darkroom (#000000 stage, #141414 panes, #1E1E1E controls).
    pub const PURE_BLACK: Self = Self {
        canvas_bg: Color32::from_rgb(0, 0, 0),
        pane: Color32::from_rgb(20, 20, 20),
        surface: Color32::from_rgb(28, 28, 28),
        pane_alt: Color32::from_rgb(36, 36, 36),
        hover: Color32::from_rgb(48, 48, 48),
        dock: Color32::from_rgb(15, 15, 15),
        hairline: Color32::from_rgba_unmultiplied_const(255, 255, 255, 20),
        hairline_strong: Color32::from_rgba_unmultiplied_const(255, 255, 255, 44),
        text: Color32::from_rgb(242, 242, 242),
        muted: Color32::from_rgb(168, 168, 168),
        faint: Color32::from_rgb(116, 116, 116),
        accent: Color32::from_rgb(45, 212, 191),
        accent_soft: Color32::from_rgba_unmultiplied_const(45, 212, 191, 34),
        accent_stroke: Color32::from_rgba_unmultiplied_const(45, 212, 191, 116),
        mach: Color32::from_rgb(245, 185, 66),
        mach_soft: Color32::from_rgba_unmultiplied_const(245, 185, 66, 36),
        mach_stroke: Color32::from_rgba_unmultiplied_const(245, 185, 66, 118),
        scrub_track: Color32::from_rgba_unmultiplied_const(255, 255, 255, 13),
        scrub_fill: Color32::from_rgba_unmultiplied_const(45, 212, 191, 48),
        danger: Color32::from_rgb(248, 113, 113),
        danger_soft: Color32::from_rgba_unmultiplied_const(248, 113, 113, 28),
        overlay_bg: Color32::from_rgba_unmultiplied_const(10, 10, 10, 218),
        overlay_text: Color32::from_rgb(242, 242, 242),
        overlay_stroke: Color32::from_rgba_unmultiplied_const(255, 255, 255, 38),
    };

    pub const SLATE: Self = Self {
        canvas_bg: Color32::from_rgb(18, 22, 28),
        pane: Color32::from_rgb(28, 34, 43),
        surface: Color32::from_rgb(35, 42, 53),
        pane_alt: Color32::from_rgb(42, 50, 63),
        hover: Color32::from_rgb(52, 62, 78),
        dock: Color32::from_rgb(24, 29, 37),
        hairline: Color32::from_rgba_unmultiplied_const(200, 220, 255, 22),
        hairline_strong: Color32::from_rgba_unmultiplied_const(200, 220, 255, 44),
        text: Color32::from_rgb(238, 243, 250),
        muted: Color32::from_rgb(158, 174, 196),
        faint: Color32::from_rgb(112, 128, 150),
        accent: Color32::from_rgb(96, 165, 250),
        accent_soft: Color32::from_rgba_unmultiplied_const(96, 165, 250, 34),
        accent_stroke: Color32::from_rgba_unmultiplied_const(96, 165, 250, 112),
        mach: Color32::from_rgb(251, 191, 36),
        mach_soft: Color32::from_rgba_unmultiplied_const(251, 191, 36, 36),
        mach_stroke: Color32::from_rgba_unmultiplied_const(251, 191, 36, 112),
        scrub_track: Color32::from_rgba_unmultiplied_const(200, 220, 255, 14),
        scrub_fill: Color32::from_rgba_unmultiplied_const(96, 165, 250, 48),
        danger: Color32::from_rgb(251, 113, 133),
        danger_soft: Color32::from_rgba_unmultiplied_const(251, 113, 133, 28),
        overlay_bg: Color32::from_rgba_unmultiplied_const(16, 21, 29, 216),
        overlay_text: Color32::from_rgb(238, 243, 250),
        overlay_stroke: Color32::from_rgba_unmultiplied_const(200, 220, 255, 40),
    };

    pub const fn for_scheme(scheme: ColorScheme) -> Self {
        match scheme {
            ColorScheme::Charcoal => Self::CHARCOAL,
            ColorScheme::PureBlack => Self::PURE_BLACK,
            ColorScheme::Slate => Self::SLATE,
        }
    }

    pub const fn floating_shadow() -> Shadow {
        Shadow {
            offset: [0, 4],
            blur: 14,
            spread: 0,
            color: Color32::from_rgba_unmultiplied_const(0, 0, 0, 110),
        }
    }

    pub fn clear_color_wgpu(self, surface_is_srgb: bool) -> wgpu::Color {
        let conv = |c: u8| {
            let s = c as f64 / 255.0;
            if !surface_is_srgb {
                return s;
            }
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        };
        wgpu::Color {
            r: conv(self.canvas_bg.r()),
            g: conv(self.canvas_bg.g()),
            b: conv(self.canvas_bg.b()),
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
    let semibold_candidates = [
        r"C:\Windows\Fonts\seguisb.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/inter/Inter-SemiBold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ];
    let mono_candidates = [
        r"C:\Windows\Fonts\CascadiaMono.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ];

    let mut prop_fallback = Vec::new();
    if let Some(prop) = try_load_first_font(&prop_candidates) {
        fonts.font_data.insert("gaslab_sans".to_owned(), prop);
        if let Some(fam) = fonts.families.get_mut(&FontFamily::Proportional) {
            fam.insert(0, "gaslab_sans".to_owned());
        }
        prop_fallback.push("gaslab_sans".to_owned());
    }
    if let Some(sb) = try_load_first_font(&semibold_candidates) {
        fonts.font_data.insert("gaslab_semibold".to_owned(), sb);
        let mut sb_list = vec!["gaslab_semibold".to_owned()];
        sb_list.extend(prop_fallback);
        if let Some(base) = fonts.families.get(&FontFamily::Proportional) {
            for f in base {
                if !sb_list.contains(f) {
                    sb_list.push(f.clone());
                }
            }
        }
        fonts
            .families
            .insert(FontFamily::Name(Arc::from(FONT_SEMIBOLD)), sb_list);
    } else if let Some(base) = fonts.families.get(&FontFamily::Proportional).cloned() {
        fonts
            .families
            .insert(FontFamily::Name(Arc::from(FONT_SEMIBOLD)), base);
    }

    if let Some(mono) = try_load_first_font(&mono_candidates) {
        fonts.font_data.insert("gaslab_mono".to_owned(), mono);
        if let Some(fam) = fonts.families.get_mut(&FontFamily::Monospace) {
            fam.insert(0, "gaslab_mono".to_owned());
        }
    }
    ctx.set_fonts(fonts);
}

pub fn apply_theme(ctx: &egui::Context, scheme: ColorScheme) {
    let pal = Palette::for_scheme(scheme);
    let mut style = Style::default();
    let mut visuals = Visuals::dark();

    visuals.override_text_color = Some(pal.text);
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.window_fill = pal.pane;
    visuals.window_stroke = Stroke::new(1.0, pal.hairline_strong);
    visuals.window_corner_radius = CornerRadius::same(4);
    visuals.extreme_bg_color = pal.surface;
    visuals.selection.bg_fill = pal.accent_soft;
    visuals.selection.stroke = Stroke::new(1.0, pal.accent);

    visuals.widgets.noninteractive.bg_fill = pal.surface;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, pal.hairline);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, pal.muted);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(3);

    visuals.widgets.inactive.bg_fill = pal.pane_alt;
    visuals.widgets.inactive.weak_bg_fill = pal.pane_alt;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, pal.hairline);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, pal.muted);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(3);

    visuals.widgets.hovered.bg_fill = pal.hover;
    visuals.widgets.hovered.weak_bg_fill = pal.hover;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, pal.hairline_strong);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, pal.text);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(3);

    visuals.widgets.active.bg_fill = pal.accent_soft;
    visuals.widgets.active.weak_bg_fill = pal.accent_soft;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, pal.accent_stroke);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, pal.text);
    visuals.widgets.active.corner_radius = CornerRadius::same(3);

    style.visuals = visuals;
    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    let mut scroll = egui::style::ScrollStyle::solid();
    scroll.bar_width = 5.0;
    scroll.bar_inner_margin = 8.0;
    scroll.bar_outer_margin = 3.0;
    scroll.handle_min_length = 28.0;
    style.spacing.scroll = scroll;
    style.interaction.selectable_labels = false;

    ctx.set_theme(egui::Theme::Dark);
    ctx.set_style_of(egui::Theme::Dark, style);
}
