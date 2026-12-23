use std::ops::RangeInclusive;

use egui::{
    Align, Align2, Button, Color32, CornerRadius, FontId, Layout, Rect, RichText, Sense, Stroke,
    StrokeKind, Ui, Vec2, pos2, vec2,
};

use crate::ui::theme::Palette;

pub fn section_title(ui: &mut Ui, pal: Palette, title: &str) {
    ui.add_space(4.0);
    ui.label(RichText::new(title).size(10.5).strong().color(pal.faint));
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 1.0), Sense::hover());
    ui.painter()
        .rect_filled(r, CornerRadius::ZERO, pal.hairline);
    ui.add_space(2.0);
}

pub fn label_row(ui: &mut Ui, pal: Palette, name: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(name).size(11.5).color(pal.muted));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new(value).monospace().size(11.0).color(pal.text));
        });
    });
}

/// Custom compact single-row camera-dial scrub bar replacing default two-row egui sliders.
pub fn slider_row(
    ui: &mut Ui,
    pal: Palette,
    name: &str,
    value_label: String,
    value: &mut f32,
    range: RangeInclusive<f32>,
) {
    let enabled = ui.is_enabled();
    let width = ui.available_width().max(80.0);
    let sense = if enabled {
        Sense::click_and_drag()
    } else {
        Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 26.0), sense);

    let min = *range.start();
    let max = *range.end();
    let span = (max - min).max(1e-6);

    if enabled
        && (resp.clicked() || resp.dragged())
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let t = ((pos.x - rect.min.x) / rect.width().max(1.0)).clamp(0.0, 1.0);
        *value = min + t * span;
    }

    let t = ((*value - min) / span).clamp(0.0, 1.0);
    let painter = ui.painter();
    let alpha_scale = if enabled { 1.0 } else { 0.42 };
    let fade = |c: Color32| {
        if enabled {
            c
        } else {
            Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), (c.a() as f32 * alpha_scale) as u8)
        }
    };

    painter.rect_filled(rect, CornerRadius::same(4), fade(pal.scrub_track));

    let fill_w = (rect.width() * t).max(0.0);
    if fill_w > 0.5 {
        let fill_rect = Rect::from_min_size(rect.min, vec2(fill_w, rect.height()));
        painter.rect_filled(fill_rect, CornerRadius::same(4), fade(pal.scrub_fill));
    }

    let cursor_x = (rect.min.x + fill_w).clamp(rect.min.x + 2.0, rect.max.x - 2.0);
    painter.line_segment(
        [
            pos2(cursor_x, rect.min.y + 4.0),
            pos2(cursor_x, rect.max.y - 4.0),
        ],
        Stroke::new(1.8, fade(pal.accent)),
    );

    let border = if !enabled {
        pal.hairline
    } else if resp.dragged() {
        pal.accent_stroke
    } else if resp.hovered() {
        pal.hairline_strong
    } else {
        pal.hairline
    };
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );

    painter.text(
        pos2(rect.min.x + 8.0, rect.center().y),
        Align2::LEFT_CENTER,
        name,
        FontId::proportional(11.5),
        fade(pal.muted),
    );
    painter.text(
        pos2(rect.max.x - 8.0, rect.center().y),
        Align2::RIGHT_CENTER,
        value_label,
        FontId::monospace(11.0),
        fade(pal.text),
    );

    if enabled && (resp.hovered() || resp.dragged()) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
}

pub fn segmented_pair<T: Copy + PartialEq>(
    ui: &mut Ui,
    pal: Palette,
    left: (&str, T),
    right: (&str, T),
    current: &mut T,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let w = (ui.available_width() - 4.0) * 0.5;
        if seg_btn(ui, pal, left.0, *current == left.1, vec2(w, 24.0)) {
            *current = left.1;
        }
        if seg_btn(ui, pal, right.0, *current == right.1, vec2(w, 24.0)) {
            *current = right.1;
        }
    });
}

pub fn segmented_triple(ui: &mut Ui, pal: Palette, choices: &[u32; 3], current: &mut u32) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let w = (ui.available_width() - 8.0) / 3.0;
        for &val in choices {
            if seg_btn(ui, pal, &val.to_string(), *current == val, vec2(w, 24.0)) {
                *current = val;
            }
        }
    });
}

pub fn seg_btn(ui: &mut Ui, pal: Palette, label: &str, active: bool, size: Vec2) -> bool {
    let btn = Button::new(RichText::new(label).size(11.0).color(if active {
        pal.accent
    } else {
        pal.muted
    }))
    .fill(if active {
        pal.accent_soft
    } else {
        pal.pane_alt
    })
    .stroke(Stroke::new(
        1.0,
        if active {
            pal.accent_stroke
        } else {
            pal.hairline
        },
    ))
    .corner_radius(CornerRadius::same(4))
    .min_size(size);
    ui.add(btn).clicked()
}

pub fn status_pill(ui: &mut Ui, pal: Palette, label: &str, tint: Color32, size: Vec2) {
    let pill = Button::new(RichText::new(label).monospace().size(10.5).color(tint))
        .fill(pal.pane_alt)
        .stroke(Stroke::new(1.0, pal.hairline))
        .corner_radius(CornerRadius::same(4))
        .min_size(size)
        .sense(Sense::hover());
    ui.add(pill);
}

pub fn icon_btn(
    ui: &mut Ui,
    pal: Palette,
    size: Vec2,
    active: bool,
    tooltip: &str,
    draw_icon: impl FnOnce(&egui::Painter, egui::Pos2, Color32),
) -> bool {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let painter = ui.painter();
    let fill = if active {
        pal.accent_soft
    } else if resp.hovered() {
        pal.hover
    } else {
        Color32::TRANSPARENT
    };
    let fg = if active {
        pal.accent
    } else if resp.hovered() {
        pal.text
    } else {
        pal.muted
    };
    painter.rect_filled(rect, CornerRadius::same(4), fill);
    if active {
        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0, pal.accent_stroke),
            StrokeKind::Inside,
        );
    }
    draw_icon(painter, rect.center(), fg);
    resp.on_hover_text(tooltip).clicked()
}
