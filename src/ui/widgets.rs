use crate::ui::theme;
use egui::{
    Align, Button, Color32, CornerRadius, Layout, RichText, Sense, Slider, Stroke, StrokeKind, Ui,
    Vec2, vec2,
};

pub fn section_title(ui: &mut Ui, title: &str) {
    ui.add_space(4.0);
    ui.label(
        RichText::new(title)
            .monospace()
            .size(9.5)
            .color(theme::FAINT),
    );
    ui.separator();
}

pub fn label_row(ui: &mut Ui, name: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(name).size(11.0).color(theme::MUTED));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(value)
                    .monospace()
                    .size(10.5)
                    .color(theme::TEXT),
            );
        });
    });
}

pub fn slider_row(
    ui: &mut Ui,
    name: &str,
    value_label: String,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
) {
    label_row(ui, name, &value_label);
    let width = ui.available_width();
    ui.scope(|ui| {
        let style = ui.style_mut();
        style.spacing.slider_width = width;
        style.spacing.slider_rail_height = 6.0;
        style.visuals.slider_trailing_fill = true;
        style.visuals.selection.bg_fill = Color32::from_rgba_unmultiplied_const(98, 234, 211, 150);
        style.visuals.widgets.inactive.bg_fill = Color32::from_rgb(44, 58, 78);
        style.visuals.widgets.inactive.fg_stroke =
            Stroke::new(1.5, Color32::from_rgb(206, 222, 240));
        style.visuals.widgets.hovered.bg_fill = Color32::from_rgb(72, 96, 124);
        style.visuals.widgets.hovered.fg_stroke = Stroke::new(1.8, theme::ACCENT);
        style.visuals.widgets.active.bg_fill = theme::ACCENT;
        style.visuals.widgets.active.fg_stroke = Stroke::new(1.8, Color32::WHITE);
        ui.add(Slider::new(value, range).show_value(false));
    });
}

pub fn icon_button(
    ui: &mut Ui,
    size: Vec2,
    radius: u8,
    tooltip: &str,
    draw_icon: impl FnOnce(&egui::Painter, egui::Pos2, Color32),
) -> bool {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let painter = ui.painter();
    let fill = if resp.hovered() {
        theme::BG_BUTTON_ACTIVE
    } else {
        theme::BG_BUTTON
    };
    let border = if resp.hovered() {
        theme::LINE_STRONG
    } else {
        theme::LINE
    };
    let fg = if resp.hovered() {
        theme::TEXT
    } else {
        theme::MUTED
    };
    painter.rect_filled(rect, CornerRadius::same(radius), fill);
    painter.rect_stroke(
        rect,
        CornerRadius::same(radius),
        Stroke::new(1.0, border),
        StrokeKind::Middle,
    );
    draw_icon(painter, rect.center(), fg);
    resp.on_hover_text(tooltip).clicked()
}

pub fn segmented_pair<T: Copy + PartialEq>(
    ui: &mut Ui,
    left: (&str, T),
    right: (&str, T),
    current: &mut T,
) {
    ui.horizontal(|ui| {
        let w = (ui.available_width() - 4.0) * 0.5;
        if seg_btn(ui, left.0, *current == left.1, vec2(w, 26.0)) {
            *current = left.1;
        }
        if seg_btn(ui, right.0, *current == right.1, vec2(w, 26.0)) {
            *current = right.1;
        }
    });
}

pub fn segmented_triple(ui: &mut Ui, choices: &[u32; 3], current: &mut u32) {
    ui.horizontal(|ui| {
        let w = (ui.available_width() - 8.0) / 3.0;
        for &val in choices {
            if seg_btn(ui, &val.to_string(), *current == val, vec2(w, 26.0)) {
                *current = val;
            }
        }
    });
}

pub fn seg_btn(ui: &mut Ui, label: &str, active: bool, size: Vec2) -> bool {
    let btn = Button::new(
        RichText::new(label)
            .monospace()
            .size(10.5)
            .color(if active { theme::TEXT } else { theme::MUTED }),
    )
    .fill(if active {
        theme::BG_BUTTON_ACTIVE
    } else {
        theme::BG_SEGMENT
    })
    .stroke(Stroke::new(
        1.0,
        if active {
            theme::LINE_STRONG
        } else {
            theme::LINE
        },
    ))
    .corner_radius(CornerRadius::same(7))
    .min_size(size);
    ui.add(btn).clicked()
}

pub fn status_pill(ui: &mut Ui, label: &str, tint: Color32, size: Vec2) {
    let pill = Button::new(RichText::new(label).monospace().size(10.0).color(tint))
        .fill(theme::BG_SEGMENT)
        .stroke(Stroke::new(1.0, theme::LINE))
        .corner_radius(CornerRadius::same(7))
        .min_size(size)
        .sense(Sense::hover());
    ui.add(pill);
}
