use egui::{Color32, Painter, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};

use crate::tool::ToolKind;

pub fn draw_tool_icon(painter: &Painter, center: Pos2, tool: ToolKind, color: Color32) {
    let stroke = Stroke::new(1.5, color);
    match tool {
        ToolKind::Tracer => {
            draw_wave(painter, center + vec2(0.0, -3.2), 6.2, 1.8, stroke);
            draw_wave(painter, center + vec2(0.0, 0.8), 7.0, 2.0, stroke);
            draw_wave(painter, center + vec2(0.0, 4.8), 5.0, 1.4, stroke);
        }
        ToolKind::Stir => {
            let mut pts = Vec::with_capacity(14);
            for k in 0..13 {
                let t = k as f32 / 12.0;
                let angle = -0.4 + t * 5.0;
                let r = 1.8 + t * 5.2;
                pts.push(pos2(center.x + angle.cos() * r, center.y + angle.sin() * r));
            }
            painter.line(pts, stroke);
            let tip = pos2(center.x + 6.5, center.y - 2.3);
            painter.line_segment([tip, tip + vec2(-2.9, -1.5)], stroke);
            painter.line_segment([tip, tip + vec2(-1.3, 2.9)], stroke);
        }
        ToolKind::Temperature => {
            let stem = Rect::from_center_size(center + vec2(-1.0, -1.8), vec2(3.6, 9.0));
            painter.rect_stroke(stem, 1.8, stroke, StrokeKind::Middle);
            painter.circle_filled(center + vec2(-1.0, 4.6), 3.0, color);
            for dy in [-4.0, -1.3, 1.4] {
                painter.line_segment(
                    [center + vec2(2.8, dy), center + vec2(5.4, dy)],
                    Stroke::new(1.2, color),
                );
            }
        }
        ToolKind::Solid => {
            let sq = Rect::from_min_size(center + vec2(-6.4, -5.4), vec2(8.0, 8.0));
            painter.rect_stroke(sq, 1.5, stroke, StrokeKind::Middle);
            painter.circle_stroke(center + vec2(3.0, 2.6), 3.8, stroke);
        }
        ToolKind::Boundary => {
            painter.line_segment(
                [center + vec2(-5.4, -5.4), center + vec2(5.4, -5.4)],
                stroke,
            );
            painter.line_segment([center + vec2(-5.4, 5.4), center + vec2(5.4, 5.4)], stroke);
            painter.line_segment([center + vec2(5.4, -5.4), center + vec2(5.4, -2.2)], stroke);
            painter.line_segment([center + vec2(5.4, 2.2), center + vec2(5.4, 5.4)], stroke);
            painter.line_segment([center + vec2(-6.8, 0.0), center + vec2(1.4, 0.0)], stroke);
            painter.line_segment([center + vec2(1.4, 0.0), center + vec2(-1.4, -2.5)], stroke);
            painter.line_segment([center + vec2(1.4, 0.0), center + vec2(-1.4, 2.5)], stroke);
        }
        ToolKind::Emitter => {
            let hub = center + vec2(-2.6, 0.0);
            painter.circle_stroke(hub, 3.2, stroke);
            painter.circle_filled(hub, 1.2, color);
            let jet = Stroke::new(1.3, color);
            painter.line_segment([center + vec2(1.6, 0.0), center + vec2(6.8, 0.0)], jet);
            painter.line_segment([center + vec2(1.3, -2.5), center + vec2(5.8, -4.6)], jet);
            painter.line_segment([center + vec2(1.3, 2.5), center + vec2(5.8, 4.6)], jet);
        }
    }
}

pub fn draw_pane_toggle_icon(painter: &Painter, center: Pos2, is_left: bool, color: Color32) {
    let stroke = Stroke::new(1.3, color);
    let r = Rect::from_center_size(center, vec2(13.0, 10.5));
    painter.rect_stroke(r, 1.5, stroke, StrokeKind::Middle);
    let div_x = if is_left {
        r.min.x + 4.5
    } else {
        r.max.x - 4.5
    };
    painter.line_segment([pos2(div_x, r.min.y), pos2(div_x, r.max.y)], stroke);
}

pub fn draw_reset_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.4, color);
    let mut pts = Vec::with_capacity(13);
    for k in 0..=12 {
        let t = k as f32 / 12.0;
        let angle = -0.6 + t * 4.8;
        let r = 4.8;
        pts.push(pos2(center.x + angle.cos() * r, center.y + angle.sin() * r));
    }
    painter.line(pts, stroke);
    let tip = pos2(
        center.x + (-0.6_f32).cos() * 4.8,
        center.y + (-0.6_f32).sin() * 4.8,
    );
    painter.line_segment([tip, tip + vec2(-3.2, -0.4)], stroke);
    painter.line_segment([tip, tip + vec2(-0.4, -3.2)], stroke);
}

pub fn draw_sun_moon_icon(painter: &Painter, center: Pos2, is_light: bool, color: Color32) {
    let stroke = Stroke::new(1.35, color);
    if is_light {
        painter.circle_stroke(center, 3.0, stroke);
        for k in 0..8 {
            let a = (k as f32) * std::f32::consts::FRAC_PI_4;
            let p0 = pos2(center.x + a.cos() * 4.6, center.y + a.sin() * 4.6);
            let p1 = pos2(center.x + a.cos() * 6.2, center.y + a.sin() * 6.2);
            painter.line_segment([p0, p1], stroke);
        }
    } else {
        let mut pts = Vec::with_capacity(11);
        for k in 0..=10 {
            let a = 0.65 + (k as f32 / 10.0) * 4.3;
            pts.push(pos2(center.x + a.cos() * 4.8, center.y + a.sin() * 4.8));
        }
        painter.line(pts, stroke);
    }
}

pub fn draw_play_pause_icon(painter: &Painter, center: Pos2, paused: bool, color: Color32) {
    if paused {
        let pts = vec![
            center + vec2(-3.0, -4.2),
            center + vec2(4.2, 0.0),
            center + vec2(-3.0, 4.2),
        ];
        painter.add(egui::Shape::convex_polygon(pts, color, Stroke::NONE));
    } else {
        let stroke = Stroke::new(2.0, color);
        painter.line_segment(
            [center + vec2(-2.5, -4.0), center + vec2(-2.5, 4.0)],
            stroke,
        );
        painter.line_segment([center + vec2(2.5, -4.0), center + vec2(2.5, 4.0)], stroke);
    }
}

pub fn draw_close_icon(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.5, color);
    let r = 4.0;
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
