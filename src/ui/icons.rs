use egui::{Color32, Painter, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};

use crate::tool::ToolKind;

pub fn draw_tool_icon(painter: &Painter, center: Pos2, tool: ToolKind, color: Color32) {
    let stroke = Stroke::new(1.6, color);
    match tool {
        ToolKind::Tracer => {
            draw_wave(painter, center + vec2(0.0, -3.5), 7.0, 2.0, stroke);
            draw_wave(painter, center + vec2(0.0, 1.0), 8.0, 2.2, stroke);
            draw_wave(painter, center + vec2(0.0, 5.5), 5.5, 1.5, stroke);
        }
        ToolKind::Stir => {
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
            let stem = Rect::from_center_size(center + vec2(-1.0, -2.0), vec2(4.0, 10.0));
            painter.rect_stroke(stem, 2.0, stroke, StrokeKind::Middle);
            painter.circle_filled(center + vec2(-1.0, 5.2), 3.3, color);
            for dy in [-4.5, -1.5, 1.5] {
                painter.line_segment(
                    [center + vec2(3.0, dy), center + vec2(6.0, dy)],
                    Stroke::new(1.3, color),
                );
            }
        }
        ToolKind::Solid => {
            let sq = Rect::from_min_size(center + vec2(-7.0, -6.0), vec2(9.0, 9.0));
            painter.rect_stroke(sq, 2.0, stroke, StrokeKind::Middle);
            painter.circle_stroke(center + vec2(3.5, 3.0), 4.2, stroke);
        }
        ToolKind::Boundary => {
            // Domain frame with inflow arrow on left and open dashed edge on right
            painter.line_segment(
                [center + vec2(-6.0, -6.0), center + vec2(6.0, -6.0)],
                stroke,
            );
            painter.line_segment([center + vec2(-6.0, 6.0), center + vec2(6.0, 6.0)], stroke);
            painter.line_segment([center + vec2(6.0, -6.0), center + vec2(6.0, -2.5)], stroke);
            painter.line_segment([center + vec2(6.0, 2.5), center + vec2(6.0, 6.0)], stroke);
            painter.line_segment([center + vec2(-7.5, 0.0), center + vec2(1.5, 0.0)], stroke);
            painter.line_segment([center + vec2(1.5, 0.0), center + vec2(-1.5, -2.8)], stroke);
            painter.line_segment([center + vec2(1.5, 0.0), center + vec2(-1.5, 2.8)], stroke);
        }
        ToolKind::Emitter => {
            // Persistent emitter ring + directional jet streamlines
            let hub = center + vec2(-3.0, 0.0);
            painter.circle_stroke(hub, 3.6, stroke);
            painter.circle_filled(hub, 1.3, color);
            let jet = Stroke::new(1.4, color);
            painter.line_segment([center + vec2(1.8, 0.0), center + vec2(7.5, 0.0)], jet);
            painter.line_segment([center + vec2(1.5, -2.8), center + vec2(6.5, -5.0)], jet);
            painter.line_segment([center + vec2(1.5, 2.8), center + vec2(6.5, 5.0)], jet);
        }
    }
}

pub fn draw_clear_tracer_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.4, color);
    draw_wave(painter, center + vec2(0.0, -2.5), 6.0, 1.6, stroke);
    draw_wave(painter, center + vec2(0.0, 2.5), 6.0, 1.6, stroke);
    painter.line_segment(
        [center + vec2(-6.0, 5.5), center + vec2(6.0, -5.5)],
        Stroke::new(1.6, color),
    );
}

pub fn draw_clear_flow_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.5, color);
    let mut pts = Vec::with_capacity(13);
    for k in 0..=12 {
        let t = k as f32 / 12.0;
        let angle = -0.7 + t * 4.9;
        let r = 5.4;
        pts.push(pos2(center.x + angle.cos() * r, center.y + angle.sin() * r));
    }
    painter.line(pts, stroke);
    let tip = pos2(
        center.x + (-0.7_f32).cos() * 5.4,
        center.y + (-0.7_f32).sin() * 5.4,
    );
    painter.line_segment([tip, tip + vec2(-3.5, -0.3)], stroke);
    painter.line_segment([tip, tip + vec2(-0.5, -3.5)], stroke);
}

pub fn draw_clear_solids_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.4, color);
    let sq = Rect::from_center_size(center, vec2(10.0, 10.0));
    painter.rect_stroke(sq, 2.0, stroke, StrokeKind::Middle);
    painter.line_segment(
        [center + vec2(-6.0, 6.0), center + vec2(6.0, -6.0)],
        Stroke::new(1.6, color),
    );
}

pub fn draw_clear_temp_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.3, color);
    let stem = Rect::from_center_size(center + vec2(0.0, -1.5), vec2(3.6, 8.0));
    painter.rect_stroke(stem, 1.8, stroke, StrokeKind::Middle);
    painter.circle_filled(center + vec2(0.0, 4.2), 2.5, color);
    painter.line_segment(
        [center + vec2(-6.0, 6.0), center + vec2(6.0, -6.0)],
        Stroke::new(1.6, color),
    );
}

pub fn draw_reset_boundaries_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.5, color);
    let frame = Rect::from_center_size(center, vec2(10.5, 10.5));
    painter.rect_stroke(frame, 1.5, stroke, StrokeKind::Middle);
    painter.rect_stroke(
        Rect::from_center_size(center, vec2(5.0, 5.0)),
        1.0,
        Stroke::new(1.1, color),
        StrokeKind::Middle,
    );
}

pub fn draw_clear_emitters_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.4, color);
    painter.circle_stroke(center, 4.6, stroke);
    painter.circle_filled(center, 1.4, color);
    painter.line_segment(
        [center + vec2(-6.0, 6.0), center + vec2(6.0, -6.0)],
        Stroke::new(1.6, color),
    );
}

pub fn draw_close_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.7, color);
    let r = 4.5;
    painter.line_segment([center + vec2(-r, -r), center + vec2(r, r)], stroke);
    painter.line_segment([center + vec2(r, -r), center + vec2(-r, r)], stroke);
}

pub fn draw_chevron_icon(painter: &Painter, center: Pos2, up: bool, color: Color32) {
    let stroke = Stroke::new(1.6, color);
    let dy = if up { -2.2 } else { 2.2 };
    let pts = vec![
        center + vec2(-4.0, -dy),
        center + vec2(0.0, dy),
        center + vec2(4.0, -dy),
    ];
    painter.line(pts, stroke);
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
