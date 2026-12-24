use bytemuck::{Pod, Zeroable};

use crate::config::ViewLayoutState;
use crate::layout::WorkspaceLayout;

pub const MAX_PANELS: usize = 5;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PanelUniform {
    pub rect_px: [f32; 4],
    pub grid_dims: [u32; 2],
    pub corner_radius_px: f32,
    pub view_mode: u32,
    pub pointer_uv: [f32; 2],
    pub brush_radius_uv: f32,
    pub refraction: f32,
    pub accent_rgb: [f32; 3],
    pub flags: u32,
    pub bloom: f32,
    pub time_sec: f32,
    pub lic_strength: f32,
    /// `bits 0..2 = CanvasStyle`, `bit 8 = lic_all_views`.
    pub optics_mode: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn build_panel_uniforms(
    layout: &WorkspaceLayout,
    views: &ViewLayoutState,
    grid_dims: [u32; 2],
    ppp: f32,
    pointer_uv: [f32; 2],
    brush_radius_uv: f32,
    refraction: f32,
    bloom: f32,
    accent_rgb: [f32; 3],
    base_flags: u32,
    time_sec: f32,
    lic_strength: f32,
    optics_mode: u32,
) -> Vec<PanelUniform> {
    let mut out = Vec::with_capacity(MAX_PANELS);
    let main_px = layout.sim_viewport.scale(ppp);
    out.push(PanelUniform {
        rect_px: [main_px.x, main_px.y, main_px.w, main_px.h],
        grid_dims,
        corner_radius_px: 4.0 * ppp,
        view_mode: views.main as u32,
        pointer_uv,
        brush_radius_uv,
        refraction,
        accent_rgb,
        flags: base_flags | 4,
        bloom,
        time_sec,
        lic_strength,
        optics_mode,
    });

    for (i, card_opt) in layout.diag_cards.iter().enumerate() {
        let Some(card) = card_opt else { continue };
        let px = card.scale(ppp);
        out.push(PanelUniform {
            rect_px: [px.x, px.y, px.w, px.h],
            grid_dims,
            corner_radius_px: 0.0,
            view_mode: views.diag_slots[i] as u32,
            pointer_uv,
            brush_radius_uv,
            refraction,
            accent_rgb,
            flags: base_flags,
            bloom: 0.0,
            time_sec,
            lic_strength: lic_strength * 0.75,
            optics_mode,
        });
    }
    out
}
