use crate::fluid::emitter::{EmitterGpu, MatterKind, ThermalMode};
use crate::fluid::solid::ShapeGpu;
use crate::input::solid_rot_handle_uv;
use crate::layout::WorkspaceLayout;
use egui::{
    Align2, Area, Color32, Context, FontId, Id, Order, Painter, Pos2, Shape, Stroke, pos2, vec2,
};

fn emitter_rgb(e: EmitterGpu) -> [u8; 3] {
    let smoke_rgb = if e.matter() == MatterKind::Smoke {
        e.color_rgb_u8()
    } else {
        [0; 3]
    };
    crate::tool::emitter_overlay_rgb_u8(e.matter(), e.thermal_mode(), smoke_rgb)
}

fn paint_dashed_circle(painter: &Painter, center: Pos2, radius: f32, stroke: Stroke) {
    let segs = ((radius * 0.65).round() as usize).clamp(12, 32);
    let step = std::f32::consts::TAU / segs as f32;
    let dash = step * 0.56;
    for k in 0..segs {
        let a0 = k as f32 * step;
        let a1 = a0 + dash;
        let p0 = pos2(center.x + radius * a0.cos(), center.y + radius * a0.sin());
        let p1 = pos2(center.x + radius * a1.cos(), center.y + radius * a1.sin());
        painter.line_segment([p0, p1], stroke);
    }
}

fn paint_arrowhead(
    painter: &Painter,
    tip: Pos2,
    ux: f32,
    uy: f32,
    len: f32,
    half_w: f32,
    col: Color32,
) {
    let px = -uy;
    let py = ux;
    let base = pos2(tip.x - ux * len, tip.y - uy * len);
    let left = pos2(base.x + px * half_w, base.y + py * half_w);
    let right = pos2(base.x - px * half_w, base.y - py * half_w);
    painter.add(Shape::convex_polygon(
        vec![tip, left, right],
        col,
        Stroke::NONE,
    ));
}

fn draw_single_emitter(
    painter: &Painter,
    sim: egui::Rect,
    e: EmitterGpu,
    is_preview: bool,
    is_selected: bool,
    is_hovered: bool,
    tool_active: bool,
) {
    if !e.is_active() {
        return;
    }
    let [u, v] = e.pos();
    let center = pos2(sim.min.x + u * sim.width(), sim.min.y + v * sim.height());
    let radius = (e.radius_uv() * sim.width()).max(6.0);
    let [r, g, b] = emitter_rgb(e);
    let interactive = is_preview || is_selected || is_hovered || tool_active;

    if !interactive {
        // Understated scientific instrument reticle in observation mode: zero disc wash,
        // subtle thin ring + tiny center core + crisp miniature directional arrow.
        let ring_col = Color32::from_rgba_unmultiplied(r, g, b, 118);
        let core_col = Color32::from_rgba_unmultiplied(r, g, b, 175);
        painter.circle_stroke(center, radius.min(14.0), Stroke::new(1.0, ring_col));

        // 4 subtle cardinal ticks on the reticle
        let tr = radius.min(14.0);
        for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            painter.line_segment(
                [
                    pos2(center.x + dx * (tr - 2.0), center.y + dy * (tr - 2.0)),
                    pos2(center.x + dx * (tr + 1.5), center.y + dy * (tr + 1.5)),
                ],
                Stroke::new(1.0, ring_col),
            );
        }

        if e.is_directional() {
            let [ux, uy] = e.dir_unit();
            let shaft_len = tr + 9.0;
            let tip = pos2(center.x + ux * shaft_len, center.y + uy * shaft_len);
            let shaft_end = pos2(tip.x - ux * 5.0, tip.y - uy * 5.0);
            painter.line_segment(
                [pos2(center.x + ux * 3.0, center.y + uy * 3.0), shaft_end],
                Stroke::new(1.2, core_col),
            );
            paint_arrowhead(painter, tip, ux, uy, 5.5, 2.7, core_col);
        }

        match e.thermal_mode() {
            ThermalMode::Heat => {
                let s = 3.0;
                let hc = Stroke::new(1.3, Color32::from_rgba_unmultiplied(251, 113, 133, 185));
                painter.line_segment([center + vec2(-s, 0.0), center + vec2(s, 0.0)], hc);
                painter.line_segment([center + vec2(0.0, -s), center + vec2(0.0, s)], hc);
            }
            ThermalMode::Cool => {
                let s = 3.0;
                let cc = Stroke::new(1.3, Color32::from_rgba_unmultiplied(125, 211, 252, 185));
                painter.line_segment([center + vec2(-s, 0.0), center + vec2(s, 0.0)], cc);
            }
            ThermalMode::Off => {
                painter.circle_filled(center, 2.0, core_col);
            }
        }
        return;
    }

    // Active / editing / hovered / selected mode: crisp dashed influence radius + hub + vector
    let alpha = if is_preview || is_selected || is_hovered {
        235
    } else {
        195
    };
    let ring_col = if is_selected || is_hovered {
        Color32::from_rgba_unmultiplied(245, 248, 252, 235)
    } else {
        Color32::from_rgba_unmultiplied(r, g, b, alpha)
    };
    let accent_col = Color32::from_rgba_unmultiplied(r, g, b, alpha);

    // Subtle dashed outer influence boundary (no heavy translucent disc obscuring the flow)
    paint_dashed_circle(
        painter,
        center,
        radius,
        Stroke::new(if is_selected || is_hovered { 1.4 } else { 1.1 }, ring_col),
    );
    // Crisp inner precision hub
    let hub_r = 4.5_f32.min(radius * 0.45);
    painter.circle_filled(
        center,
        hub_r,
        Color32::from_rgba_unmultiplied(18, 18, 18, 180),
    );
    painter.circle_stroke(center, hub_r, Stroke::new(1.3, ring_col));

    if e.is_directional() {
        let [ux, uy] = e.dir_unit();
        let shaft_len = radius + 12.0;
        let tip = pos2(center.x + ux * shaft_len, center.y + uy * shaft_len);
        let start = pos2(center.x + ux * hub_r, center.y + uy * hub_r);
        let shaft_end = pos2(tip.x - ux * 6.5, tip.y - uy * 6.5);
        painter.line_segment([start, shaft_end], Stroke::new(1.5, accent_col));
        paint_arrowhead(painter, tip, ux, uy, 7.0, 3.4, accent_col);
        if is_selected && tool_active {
            painter.circle_filled(tip, 3.5, Color32::WHITE);
            painter.circle_stroke(tip, 3.5, Stroke::new(1.2, accent_col));
        }
    }

    match e.thermal_mode() {
        ThermalMode::Heat => {
            let s = 3.2;
            let hc = Stroke::new(1.4, Color32::from_rgba_unmultiplied(251, 113, 133, alpha));
            painter.line_segment([center + vec2(-s, 0.0), center + vec2(s, 0.0)], hc);
            painter.line_segment([center + vec2(0.0, -s), center + vec2(0.0, s)], hc);
        }
        ThermalMode::Cool => {
            let s = 3.2;
            let cc = Stroke::new(1.4, Color32::from_rgba_unmultiplied(125, 211, 252, alpha));
            painter.line_segment([center + vec2(-s, 0.0), center + vec2(s, 0.0)], cc);
        }
        ThermalMode::Off => {
            painter.circle_filled(center, 1.8, accent_col);
        }
    }

    if is_selected {
        painter.circle_stroke(
            center,
            radius + 3.0,
            Stroke::new(1.1, Color32::from_rgba_unmultiplied(45, 212, 191, 210)),
        );
    } else if is_hovered {
        painter.circle_stroke(
            center,
            radius + 2.5,
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(248, 113, 113, 190)),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_emitter_overlays(
    ctx: &Context,
    layout: &WorkspaceLayout,
    emitters: &[EmitterGpu],
    preview: Option<EmitterGpu>,
    selected_idx: Option<usize>,
    hovered_idx: Option<usize>,
    emitter_tool_active: bool,
    clean_view: bool,
) {
    if (clean_view && preview.is_none()) || (emitters.is_empty() && preview.is_none()) {
        return;
    }
    let sim = layout.sim_viewport.to_egui();
    Area::new(Id::unique("emitter_overlays"))
        .fixed_pos(sim.min)
        .order(Order::Background)
        .interactable(false)
        .show(ctx, |ui| {
            ui.set_min_size(sim.size());
            ui.set_max_size(sim.size());
            let painter = ui.painter().with_clip_rect(sim);
            if !clean_view {
                for (idx, &e) in emitters.iter().enumerate() {
                    draw_single_emitter(
                        &painter,
                        sim,
                        e,
                        false,
                        selected_idx == Some(idx),
                        hovered_idx == Some(idx),
                        emitter_tool_active,
                    );
                }
            }
            if let Some(p) = preview {
                draw_single_emitter(&painter, sim, p, true, false, false, true);
            }
        });
}

/// Draws a direct-manipulation rotation stem & knob on the currently selected non-circle obstacle.
pub fn draw_selected_solid_handle(
    ctx: &Context,
    layout: &WorkspaceLayout,
    shape: Option<ShapeGpu>,
    solid_tool_active: bool,
    is_light_chamber: bool,
    clean_view: bool,
) {
    let Some(s) = shape else { return };
    if !solid_tool_active || clean_view {
        return;
    }
    let sim = layout.sim_viewport.to_egui();
    let Some(h_uv) = solid_rot_handle_uv(&s, sim.width()) else {
        return;
    };
    let c_uv = s.center();
    let c = pos2(
        sim.min.x + c_uv[0] * sim.width(),
        sim.min.y + c_uv[1] * sim.height(),
    );
    let h = pos2(
        sim.min.x + h_uv[0] * sim.width(),
        sim.min.y + h_uv[1] * sim.height(),
    );
    let accent = if is_light_chamber {
        Color32::from_rgb(15, 118, 110)
    } else {
        Color32::from_rgb(45, 212, 191)
    };

    Area::new(Id::unique("solid_rot_handle"))
        .fixed_pos(sim.min)
        .order(Order::Middle)
        .interactable(false)
        .show(ctx, |ui| {
            ui.set_min_size(sim.size());
            ui.set_max_size(sim.size());
            let painter = ui.painter().with_clip_rect(sim);
            painter.line_segment([c, h], Stroke::new(1.4, accent));
            painter.circle_filled(h, 4.5, Color32::WHITE);
            painter.circle_stroke(h, 4.5, Stroke::new(1.6, accent));
            painter.text(
                h + vec2(8.0, -8.0),
                Align2::LEFT_CENTER,
                format!("{:.0}°", s.angle_deg()),
                FontId::monospace(10.5),
                accent,
            );
        });
}
