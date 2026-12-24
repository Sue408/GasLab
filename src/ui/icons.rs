use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use egui::{
    Color32, ColorImage, Context, Id, Painter, Pos2, Rect, TextureHandle, TextureOptions, pos2,
    vec2,
};

use crate::tool::ToolKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Icon {
    Pointer,
    Droplets,
    Wind,
    Thermometer,
    Shapes,
    Boundary,
    Radio,
    PanelLeft,
    PanelRight,
    Play,
    Pause,
    RotateCcw,
    Undo,
    Trash,
    Copy,
    Save,
    Folder,
    ChevronDown,
    ChevronUp,
    Close,
    Eraser,
    Help,
    Plus,
    Check,
    Rainbow,
    Eye,
    EyeOff,
}

impl Icon {
    pub const fn for_tool(tool: ToolKind) -> Self {
        match tool {
            ToolKind::Select => Self::Pointer,
            ToolKind::Tracer => Self::Droplets,
            ToolKind::Stir => Self::Wind,
            ToolKind::Temperature => Self::Thermometer,
            ToolKind::Solid => Self::Shapes,
            ToolKind::Boundary => Self::Boundary,
            ToolKind::Emitter => Self::Radio,
        }
    }

    const fn svg_bytes(self) -> &'static [u8] {
        match self {
            Self::Pointer => include_bytes!("../../assets/icons/mouse-pointer-2.svg"),
            Self::Droplets => include_bytes!("../../assets/icons/droplets.svg"),
            Self::Wind => include_bytes!("../../assets/icons/wind.svg"),
            Self::Thermometer => include_bytes!("../../assets/icons/thermometer.svg"),
            Self::Shapes => include_bytes!("../../assets/icons/shapes.svg"),
            Self::Boundary => include_bytes!("../../assets/icons/arrow-right-from-line.svg"),
            Self::Radio => include_bytes!("../../assets/icons/radio.svg"),
            Self::PanelLeft => include_bytes!("../../assets/icons/panel-left.svg"),
            Self::PanelRight => include_bytes!("../../assets/icons/panel-right.svg"),
            Self::Play => include_bytes!("../../assets/icons/play.svg"),
            Self::Pause => include_bytes!("../../assets/icons/pause.svg"),
            Self::RotateCcw => include_bytes!("../../assets/icons/rotate-ccw.svg"),
            Self::Undo => include_bytes!("../../assets/icons/undo-2.svg"),
            Self::Trash => include_bytes!("../../assets/icons/trash-2.svg"),
            Self::Copy => include_bytes!("../../assets/icons/copy.svg"),
            Self::Save => include_bytes!("../../assets/icons/save.svg"),
            Self::Folder => include_bytes!("../../assets/icons/folder-open.svg"),
            Self::ChevronDown => include_bytes!("../../assets/icons/chevron-down.svg"),
            Self::ChevronUp => include_bytes!("../../assets/icons/chevron-up.svg"),
            Self::Close => include_bytes!("../../assets/icons/x.svg"),
            Self::Eraser => include_bytes!("../../assets/icons/eraser.svg"),
            Self::Help => include_bytes!("../../assets/icons/help-circle.svg"),
            Self::Plus => include_bytes!("../../assets/icons/plus.svg"),
            Self::Check => include_bytes!("../../assets/icons/check.svg"),
            Self::Rainbow => include_bytes!("../../assets/icons/rainbow.svg"),
            Self::Eye => include_bytes!("../../assets/icons/eye.svg"),
            Self::EyeOff => include_bytes!("../../assets/icons/eye-off.svg"),
        }
    }
}

#[derive(Clone, Default)]
struct IconCache {
    textures: Arc<Mutex<HashMap<(Icon, u32), TextureHandle>>>,
}

fn rasterize_svg(svg_bytes: &[u8], px: u32) -> ColorImage {
    let opt = resvg::usvg::Options::default();
    let tree = resvg::usvg::Tree::from_data(svg_bytes, &opt).expect("valid embedded Lucide SVG");
    let mut pixmap = resvg::tiny_skia::Pixmap::new(px, px).expect("allocate icon pixmap");
    let sz = tree.size();
    let sx = px as f32 / sz.width().max(1.0);
    let sy = px as f32 / sz.height().max(1.0);
    resvg::render(
        &tree,
        resvg::tiny_skia::Transform::from_scale(sx, sy),
        &mut pixmap.as_mut(),
    );
    ColorImage::from_rgba_premultiplied([px as usize, px as usize], pixmap.data())
}

fn get_or_load_texture(ctx: &Context, icon: Icon, px: u32) -> TextureHandle {
    let cache = ctx.data_mut(|d| {
        d.get_temp_mut_or_default::<IconCache>(Id::unique("lucide_icon_cache"))
            .clone()
    });
    let mut guard = cache.textures.lock().expect("icon cache lock");
    if let Some(handle) = guard.get(&(icon, px)) {
        return handle.clone();
    }
    let img = rasterize_svg(icon.svg_bytes(), px);
    let name = format!("lucide_{icon:?}_{px}");
    let handle = ctx.load_texture(name, img, TextureOptions::LINEAR);
    guard.insert((icon, px), handle.clone());
    handle
}

/// Paints a crisp DPI-aware Lucide SVG icon centered at `center`, tinted to `color`.
pub fn paint_icon(painter: &Painter, center: Pos2, size_pt: f32, icon: Icon, color: Color32) {
    let ppp = painter.ctx().pixels_per_point();
    let px = (size_pt * ppp).round().clamp(14.0, 96.0) as u32;
    let tex = get_or_load_texture(painter.ctx(), icon, px);
    let rect = Rect::from_center_size(center, vec2(size_pt, size_pt));
    let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    painter.image(tex.id(), rect, uv, color);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_embedded_lucide_svgs_rasterize_cleanly() {
        let all = [
            Icon::Pointer,
            Icon::Droplets,
            Icon::Wind,
            Icon::Thermometer,
            Icon::Shapes,
            Icon::Boundary,
            Icon::Radio,
            Icon::PanelLeft,
            Icon::PanelRight,
            Icon::Play,
            Icon::Pause,
            Icon::RotateCcw,
            Icon::Undo,
            Icon::Trash,
            Icon::Copy,
            Icon::Save,
            Icon::Folder,
            Icon::ChevronDown,
            Icon::ChevronUp,
            Icon::Close,
            Icon::Eraser,
            Icon::Help,
            Icon::Plus,
            Icon::Check,
            Icon::Rainbow,
            Icon::Eye,
            Icon::EyeOff,
        ];
        for icon in all {
            let img = rasterize_svg(icon.svg_bytes(), 32);
            assert_eq!(img.resolution(), [32, 32]);
            let non_zero = img.pixels().iter().filter(|p| p.a() > 0).count();
            assert!(non_zero > 20, "icon {icon:?} rasterized empty");
        }
    }
}
