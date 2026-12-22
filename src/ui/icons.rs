use egui::{Color32, Painter, Pos2, Rect, Stroke, pos2, vec2};

use crate::tool::ToolKind;

pub fn draw_tool_icon(painter: &Painter, center: Pos2, tool: ToolKind, color: Color32) {
    let stroke = Stroke::new(1.6, color);
    match tool {
        ToolKind::Tracer => {
            // Layered gas plume / smoke waves
            draw_wave(painter, center + vec2(0.0, -3.5), 7.0, 2.0, stroke);
            draw_wave(painter, center + vec2(0.0, 1.0), 8.0, 2.2, stroke);
            draw_wave(painter, center + vec2(0.0, 5.5), 5.5, 1.5, stroke);
        }
        ToolKind::Stir => {
            // Circular vortex swirl + tangential arrow head
            let mut pts = Vec::with_capacity(14);
            for k in 0..13 {
                let t = k as f32 / 12.0;
                let angle = -0.4 + t * 5.0;
                let r = 2.0 + t * 5.8;
                pts.push(pos2(center.x + angle.cos() * r, center.y + angle.sin() * r));
            }
            painter.line(pts, stroke);
            let tip = pos2(center.x + 7.2, center.y - 2.6);
            painter.line_segment([tip, tip + vec2(-3.2, -1.6)], stroke);
            painter.line_segment([tip, tip + vec2(-1.4, 3.2)], stroke);
        }
        ToolKind::Temperature => {
            // Thermometer stem + bulb + tick marks
            let stem = Rect::from_center_size(center + vec2(-1.0, -2.0), vec2(4.0, 10.0));
            painter.rect_stroke(stem, 2.0, stroke, egui::StrokeKind::Middle);
            painter.circle_filled(center + vec2(-1.0, 5.2), 3.3, color);
            for dy in [-4.5, -1.5, 1.5] {
                painter.line_segment(
                    [center + vec2(3.0, dy), center + vec2(6.0, dy)],
                    Stroke::new(1.3, color),
                );
            }
        }
        ToolKind::Solid => {
            // Overlapping geometric obstacles (rect + circle)
            let sq = Rect::from_min_size(center + vec2(-7.0, -6.0), vec2(9.0, 9.0));
            painter.rect_stroke(sq, 2.0, stroke, egui::StrokeKind::Middle);
            painter.circle_stroke(center + vec2(3.5, 3.0), 4.2, stroke);
        }
    }
}

pub fn draw_clear_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.6, color);
    let r = 5.2;
    painter.line_segment([center + vec2(-r, -r), center + vec2(r, r)], stroke);
    painter.line_segment([center + vec2(r, -r), center + vec2(-r, r)], stroke);
}

fn draw_wave(painter: &Painter, center: Pos2, half_w: f32, amp: f32, stroke: Stroke) {
    let mut pts = Vec::with_capacity(9);
    for k in 0..=8 {
        let t = k as f32 / 8.0;
        let x = center.x - half_w + t * 2.0 * half_w;
        let y = center.y + (t * std::f32::consts::TAU).sin() * amp;
        pts.push(pos2(x, y));
    }
    painter.line(pts, stroke);
}
