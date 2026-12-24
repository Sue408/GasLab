use std::ops::RangeInclusive;

use egui::{
    Align, Align2, Color32, CornerRadius, FontFamily, FontId, Frame, Layout, Margin, Rect,
    RichText, Sense, Stroke, StrokeKind, TextFormat, Ui, Vec2, pos2, text::LayoutJob, vec2,
};

use crate::ui::icons::{self, Icon};
use crate::ui::theme::{Palette, font_semibold};

/// Flat CFD workbench section separated by a crisp 1px rule (no nested card boxes).
pub fn surface_card(
    ui: &mut Ui,
    pal: Palette,
    title: &str,
    badge: Option<&str>,
    add_contents: impl FnOnce(&mut Ui),
) {
    Frame::NONE
        .inner_margin(Margin {
            left: 2,
            right: 2,
            top: 4,
            bottom: 8,
        })
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            if !title.is_empty() {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(title.to_uppercase())
                            .font(font_semibold(10.5))
                            .color(pal.faint),
                    );
                    if let Some(b) = badge {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(RichText::new(b).monospace().size(11.0).color(pal.muted));
                        });
                    }
                });
                let (sep, _) =
                    ui.allocate_exact_size(vec2(ui.available_width(), 2.0), Sense::hover());
                ui.painter().line_segment(
                    [
                        pos2(sep.min.x, sep.min.y + 0.5),
                        pos2(sep.max.x, sep.min.y + 0.5),
                    ],
                    Stroke::new(1.0, pal.hairline),
                );
            }
            add_contents(ui);
        });
}

/// Lightweight native math/script typography via `egui::LayoutJob`.
/// Supports `_x` / `_{abc}` true lowered subscripts and `^x` / `^{abc}` raised superscripts
/// with zero external dependencies and crisp DPI-aware native font rendering.
pub fn math_job(text: &str, size: f32, family: FontFamily, color: Color32) -> LayoutJob {
    let mut job = LayoutJob::default();
    let base_fmt = TextFormat {
        font_id: FontId::new(size, family.clone()),
        color,
        valign: Align::Center,
        ..Default::default()
    };
    let sub_fmt = TextFormat {
        font_id: FontId::new((size * 0.72).max(8.0), family.clone()),
        color,
        valign: Align::BOTTOM,
        ..Default::default()
    };
    let sup_fmt = TextFormat {
        font_id: FontId::new((size * 0.72).max(8.0), family),
        color,
        valign: Align::TOP,
        ..Default::default()
    };

    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut run_start = 0usize;
    let flush = |job: &mut LayoutJob, start: usize, end: usize| {
        if end > start {
            job.append(&text[start..end], 0.0, base_fmt.clone());
        }
    };

    while i < bytes.len() {
        let b = bytes[i];
        if (b == b'_' || b == b'^') && i + 1 < bytes.len() {
            flush(&mut job, run_start, i);
            let fmt = if b == b'_' {
                sub_fmt.clone()
            } else {
                sup_fmt.clone()
            };
            let rest = &text[i + 1..];
            if let Some(after_brace) = rest.strip_prefix('{') {
                if let Some(close) = after_brace.find('}') {
                    job.append(&after_brace[..close], 0.0, fmt);
                    i = i + 2 + close + 1;
                    run_start = i;
                    continue;
                }
            } else if let Some(ch) = rest.chars().next() {
                let len = ch.len_utf8();
                job.append(&rest[..len], 0.0, fmt);
                i = i + 1 + len;
                run_start = i;
                continue;
            }
        }
        i += text[i..].chars().next().map_or(1, char::len_utf8);
    }
    flush(&mut job, run_start, text.len());
    job
}

pub fn label_row(ui: &mut Ui, pal: Palette, name: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(math_job(name, 12.5, FontFamily::Proportional, pal.muted));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new(value).monospace().size(12.0).color(pal.text));
        });
    });
}

/// Modern flat single-row scrub bar (30px height, crisp label & right-aligned tabular readout).
pub fn slider_row(
    ui: &mut Ui,
    pal: Palette,
    name: &str,
    value_label: String,
    value: f32,
    range: RangeInclusive<f32>,
) -> f32 {
    let mut next = value;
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
        next = min + t * span;
    }

    let t = ((next - min) / span).clamp(0.0, 1.0);
    let painter = ui.painter();
    let alpha_scale = if enabled { 1.0 } else { 0.42 };
    let fade = |c: Color32| {
        if enabled {
            c
        } else {
            Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), (c.a() as f32 * alpha_scale) as u8)
        }
    };

    painter.rect_filled(rect, CornerRadius::same(3), fade(pal.scrub_track));

    let fill_w = (rect.width() * t).max(0.0);
    if fill_w > 0.5 {
        let fill_rect = Rect::from_min_size(rect.min, vec2(fill_w, rect.height()));
        painter.rect_filled(fill_rect, CornerRadius::same(3), fade(pal.scrub_fill));
    }

    let cursor_x = (rect.min.x + fill_w).clamp(rect.min.x + 2.0, rect.max.x - 2.0);
    painter.line_segment(
        [
            pos2(cursor_x, rect.min.y + 4.0),
            pos2(cursor_x, rect.max.y - 4.0),
        ],
        Stroke::new(2.0, fade(pal.accent)),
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
        CornerRadius::same(3),
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );

    let name_galley = painter.layout_job(math_job(
        name,
        12.5,
        FontFamily::Proportional,
        fade(pal.muted),
    ));
    painter.galley(
        pos2(
            rect.min.x + 10.0,
            rect.center().y - name_galley.size().y * 0.5,
        ),
        name_galley,
        fade(pal.muted),
    );
    painter.text(
        pos2(rect.max.x - 10.0, rect.center().y),
        Align2::RIGHT_CENTER,
        value_label,
        FontId::monospace(12.0),
        fade(pal.text),
    );

    if enabled && (resp.hovered() || resp.dragged()) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    next
}

pub fn segmented_pair<T: Copy + PartialEq>(
    ui: &mut Ui,
    pal: Palette,
    left: (&str, T),
    right: (&str, T),
    current: T,
) -> Option<T> {
    let mut choice = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let w = (ui.available_width() - 6.0) * 0.5;
        if seg_btn(ui, pal, left.0, current == left.1, vec2(w, 30.0)) && current != left.1 {
            choice = Some(left.1);
        }
        if seg_btn(ui, pal, right.0, current == right.1, vec2(w, 30.0)) && current != right.1 {
            choice = Some(right.1);
        }
    });
    choice
}

pub fn segmented_triple(
    ui: &mut Ui,
    pal: Palette,
    choices: &[u32; 3],
    current: u32,
) -> Option<u32> {
    let mut choice = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let w = (ui.available_width() - 12.0) / 3.0;
        for &val in choices {
            if seg_btn(ui, pal, &val.to_string(), current == val, vec2(w, 30.0)) && current != val {
                choice = Some(val);
            }
        }
    });
    choice
}

/// Crisp non-selectable segmented button drawn directly via painter (zero text-selection capture).
pub fn seg_btn(ui: &mut Ui, pal: Palette, label: &str, active: bool, size: Vec2) -> bool {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let painter = ui.painter();
    let fill = if active {
        pal.accent_soft
    } else if resp.hovered() {
        pal.hover
    } else {
        pal.pane_alt
    };
    let stroke = if active {
        pal.accent_stroke
    } else if resp.hovered() {
        pal.hairline_strong
    } else {
        pal.hairline
    };
    let fg = if active {
        pal.accent
    } else if resp.hovered() {
        pal.text
    } else {
        pal.muted
    };
    painter.rect_filled(rect, CornerRadius::same(3), fill);
    painter.rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(1.0, stroke),
        StrokeKind::Inside,
    );
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        if active {
            font_semibold(12.5)
        } else {
            FontId::proportional(12.5)
        },
        fg,
    );
    resp.clicked()
}

pub fn action_btn(
    ui: &mut Ui,
    pal: Palette,
    icon: Option<Icon>,
    label: &str,
    size: Vec2,
    danger: bool,
) -> bool {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let painter = ui.painter();
    let fill = if danger {
        if resp.hovered() {
            Color32::from_rgba_unmultiplied(pal.danger.r(), pal.danger.g(), pal.danger.b(), 46)
        } else {
            pal.danger_soft
        }
    } else if resp.hovered() {
        pal.hover
    } else {
        pal.pane_alt
    };
    let stroke = if danger {
        Color32::from_rgba_unmultiplied(pal.danger.r(), pal.danger.g(), pal.danger.b(), 90)
    } else if resp.hovered() {
        pal.hairline_strong
    } else {
        pal.hairline
    };
    let fg = if danger { pal.danger } else { pal.text };

    painter.rect_filled(rect, CornerRadius::same(3), fill);
    painter.rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(1.0, stroke),
        StrokeKind::Inside,
    );
    if let Some(ic) = icon {
        let icon_sz = 14.0;
        let text_galley = painter.layout_no_wrap(label.to_owned(), FontId::proportional(12.5), fg);
        let total_w = icon_sz + 6.0 + text_galley.size().x;
        let x0 = rect.center().x - total_w * 0.5;
        icons::paint_icon(
            painter,
            pos2(x0 + icon_sz * 0.5, rect.center().y),
            icon_sz,
            ic,
            fg,
        );
        painter.galley(
            pos2(
                x0 + icon_sz + 6.0,
                rect.center().y - text_galley.size().y * 0.5,
            ),
            text_galley,
            fg,
        );
    } else {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(12.5),
            fg,
        );
    }
    resp.clicked()
}

pub fn icon_btn(
    ui: &mut Ui,
    pal: Palette,
    size: Vec2,
    active: bool,
    tooltip: &str,
    icon: Icon,
) -> bool {
    icon_btn_tinted(ui, pal, size, active, tooltip, icon, None)
}

pub fn icon_btn_tinted(
    ui: &mut Ui,
    pal: Palette,
    size: Vec2,
    active: bool,
    tooltip: &str,
    icon: Icon,
    danger_tint: Option<Color32>,
) -> bool {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let painter = ui.painter();
    let fill = if active {
        pal.accent_soft
    } else if resp.hovered() {
        if let Some(d) = danger_tint {
            Color32::from_rgba_unmultiplied(d.r(), d.g(), d.b(), 36)
        } else {
            pal.hover
        }
    } else {
        Color32::TRANSPARENT
    };
    let fg = if active {
        pal.accent
    } else if resp.hovered() {
        danger_tint.unwrap_or(pal.text)
    } else {
        pal.muted
    };
    painter.rect_filled(rect, CornerRadius::same(3), fill);
    if active {
        painter.rect_stroke(
            rect,
            CornerRadius::same(3),
            Stroke::new(1.0, pal.accent_stroke),
            StrokeKind::Inside,
        );
    }
    let icon_sz = (size.x.min(size.y) * 0.56).clamp(13.0, 18.0);
    icons::paint_icon(painter, rect.center(), icon_sz, icon, fg);
    resp.on_hover_text(tooltip).clicked()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_job_parses_subscripts_and_superscripts_cleanly() {
        let j1 = math_job("Lift F_L", 12.0, FontFamily::Proportional, Color32::WHITE);
        assert_eq!(j1.text, "Lift FL");
        assert_eq!(j1.sections.len(), 2);
        assert_eq!(j1.sections[1].format.valign, Align::BOTTOM);
        assert!(j1.sections[1].format.font_id.size < 10.0);

        let j2 = math_job(
            "Buoyancy a_{ref} (m/s^2)",
            12.0,
            FontFamily::Proportional,
            Color32::WHITE,
        );
        assert_eq!(j2.text, "Buoyancy aref (m/s2)");
        assert_eq!(j2.sections[1].format.valign, Align::BOTTOM);
        assert_eq!(j2.sections[3].format.valign, Align::TOP);
    }
}
