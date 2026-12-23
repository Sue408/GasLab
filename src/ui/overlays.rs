use crate::fluid::emitter::{EmitterGpu, MatterKind, ThermalMode};
use crate::fluid::solid::ShapeGpu;
use crate::input::solid_rot_handle_uv;
use crate::layout::WorkspaceLayout;
use egui::{Align2, Area, Color32, Context, FontId, Id, Order, Painter, Stroke, pos2, vec2};

fn oklab_to_srgb_u8(lab: [f32; 3]) -> [u8; 3] {
    let l_ = lab[0] + 0.396_337_78 * lab[1] + 0.215_803_76 * lab[2];
    let m_ = lab[0] - 0.105_561_35 * lab[1] - 0.063_854_17 * lab[2];
    let s_ = lab[0] - 0.089_484_18 * lab[1] - 1.291_485_5 * lab[2];
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    let lin = [
        4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_93 * s,
        -1.268_438 * l + 2.609_757_4 * m - 0.341_319_4 * s,
        -0.004_196_086 * l - 0.703_418_6 * m + 1.707_614_7 * s,
    ];
    lin.map(|c| {
        let x = c.clamp(0.0, 1.0);
        let srgb = if x <= 0.003_130_8 {
            x * 12.92
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        };
        (srgb.clamp(0.0, 1.0) * 255.0).round() as u8
    })
}

fn emitter_rgb(e: EmitterGpu) -> [u8; 3] {
    match (e.matter(), e.thermal_mode()) {
        (MatterKind::Smoke, _) => {
            oklab_to_srgb_u8([e.color_rate[0], e.color_rate[1], e.color_rate[2]])
        }
        (MatterKind::Fuel, ThermalMode::Heat) => [255, 175, 68],
        (MatterKind::Fuel, _) => [110, 200, 255],
        (MatterKind::None, ThermalMode::Heat) => [251, 113, 133],
        (MatterKind::None, ThermalMode::Cool) => [125, 211, 252],
        (MatterKind::None, ThermalMode::Off) => [98, 234, 211],
    }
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

    let ring_alpha = if is_preview || is_selected || is_hovered {
        235
    } else if tool_active {
        195
    } else {
        130
    };
    let fill_alpha = if is_preview || is_selected {
        44
    } else if is_hovered {
        56
    } else {
        22
    };
    let ring_col = if is_selected || is_hovered {
        Color32::from_rgba_unmultiplied(255, 255, 255, 240)
    } else {
        Color32::from_rgba_unmultiplied(r, g, b, ring_alpha)
    };
    let fill_col = Color32::from_rgba_unmultiplied(r, g, b, fill_alpha);

    painter.circle_filled(center, radius, fill_col);
    painter.circle_stroke(
        center,
        radius,
        Stroke::new(
            if is_preview || is_selected || is_hovered {
                1.8
            } else {
                1.3
            },
            ring_col,
        ),
    );

    let glyph_col = Color32::from_rgba_unmultiplied(r, g, b, ring_alpha);
    let glyph_stroke = Stroke::new(1.6, glyph_col);

    if e.is_directional() {
        let [ux, uy] = e.dir_unit();
        let shaft_len = radius + 12.0;
        let tip = pos2(center.x + ux * shaft_len, center.y + uy * shaft_len);
        painter.line_segment([center, tip], glyph_stroke);
        let px = -uy;
        let py = ux;
        let head = 5.5;
        let wing = 3.8;
        let left = pos2(tip.x - ux * head + px * wing, tip.y - uy * head + py * wing);
        let right = pos2(tip.x - ux * head - px * wing, tip.y - uy * head - py * wing);
        painter.line_segment([tip, left], glyph_stroke);
        painter.line_segment([tip, right], glyph_stroke);
        if is_selected && tool_active {
            painter.circle_filled(tip, 4.0, Color32::WHITE);
            painter.circle_stroke(tip, 4.0, Stroke::new(1.2, glyph_col));
        }
    }

    match e.thermal_mode() {
        ThermalMode::Heat => {
            let s = (radius * 0.40).clamp(3.0, 5.5);
            let h_stroke = Stroke::new(
                1.5,
                Color32::from_rgba_unmultiplied(251, 113, 133, ring_alpha),
            );
            painter.line_segment([center + vec2(-s, 0.0), center + vec2(s, 0.0)], h_stroke);
            painter.line_segment([center + vec2(0.0, -s), center + vec2(0.0, s)], h_stroke);
        }
        ThermalMode::Cool => {
            let s = (radius * 0.40).clamp(3.0, 5.5);
            let c_stroke = Stroke::new(
                1.5,
                Color32::from_rgba_unmultiplied(125, 211, 252, ring_alpha),
            );
            painter.line_segment([center + vec2(-s, 0.0), center + vec2(s, 0.0)], c_stroke);
        }
        ThermalMode::Off => {
            painter.circle_filled(center, 2.4, glyph_col);
        }
    }

    if is_selected {
        painter.circle_stroke(
            center,
            radius + 3.5,
            Stroke::new(1.2, Color32::from_rgba_unmultiplied(98, 234, 211, 200)),
        );
    } else if is_hovered {
        painter.circle_stroke(
            center,
            radius + 3.0,
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(251, 113, 133, 180)),
        );
    }
}

pub fn draw_emitter_overlays(
    ctx: &Context,
    layout: &WorkspaceLayout,
    emitters: &[EmitterGpu],
    preview: Option<EmitterGpu>,
    selected_idx: Option<usize>,
    hovered_idx: Option<usize>,
    emitter_tool_active: bool,
) {
    if emitters.is_empty() && preview.is_none() {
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
) {
    let Some(s) = shape else { return };
    if !solid_tool_active {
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
        Color32::from_rgb(94, 234, 212)
    };

    Area::new(Id::unique("solid_rot_handle"))
        .fixed_pos(sim.min)
        .order(Order::Middle)
        .interactable(false)
        .show(ctx, |ui| {
            ui.set_min_size(sim.size());
            ui.set_max_size(sim.size());
            let painter = ui.painter().with_clip_rect(sim);
            painter.line_segment([c, h], Stroke::new(1.5, accent));
            painter.circle_filled(h, 5.5, Color32::WHITE);
            painter.circle_stroke(h, 5.5, Stroke::new(1.8, accent));
            painter.text(
                h + vec2(9.0, -9.0),
                Align2::LEFT_CENTER,
                format!("{:.0}°", s.angle_deg()),
                FontId::monospace(10.5),
                accent,
            );
        });
}
