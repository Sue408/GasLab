use crate::fluid::emitter::{EmitterGpu, EmitterKind};
use crate::layout::WorkspaceLayout;
use egui::{Area, Color32, Context, Id, Order, Painter, Stroke, pos2, vec2};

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
    match e.kind() {
        Some(EmitterKind::Nozzle) => oklab_to_srgb_u8([
            e.color_strength[0],
            e.color_strength[1],
            e.color_strength[2],
        ]),
        Some(EmitterKind::Fan) => [98, 234, 211],
        Some(EmitterKind::Heat) => [251, 113, 133],
        Some(EmitterKind::Cool) => [125, 211, 252],
        None => [200, 210, 220],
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
    let Some(kind) = e.kind() else { return };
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

    let [dx, dy] = e.dir();
    let dir_len = (dx * dx + dy * dy).sqrt();
    let glyph_col = Color32::from_rgba_unmultiplied(r, g, b, ring_alpha);
    let glyph_stroke = Stroke::new(1.6, glyph_col);

    if dir_len > 0.01 {
        let ux = dx / dir_len;
        let uy = dy / dir_len;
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
        painter.circle_filled(center, 2.2, glyph_col);
        if is_selected && tool_active {
            painter.circle_filled(tip, 4.0, Color32::WHITE);
            painter.circle_stroke(tip, 4.0, Stroke::new(1.2, glyph_col));
        }
    } else {
        match kind {
            EmitterKind::Heat => {
                let s = (radius * 0.42).clamp(3.0, 6.0);
                painter.line_segment(
                    [center + vec2(-s, 0.0), center + vec2(s, 0.0)],
                    glyph_stroke,
                );
                painter.line_segment(
                    [center + vec2(0.0, -s), center + vec2(0.0, s)],
                    glyph_stroke,
                );
            }
            EmitterKind::Cool => {
                let s = (radius * 0.42).clamp(3.0, 6.0);
                painter.line_segment(
                    [center + vec2(-s, 0.0), center + vec2(s, 0.0)],
                    glyph_stroke,
                );
            }
            EmitterKind::Nozzle | EmitterKind::Fan => {
                painter.circle_filled(center, 2.6, glyph_col);
            }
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
