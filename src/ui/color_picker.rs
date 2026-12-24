use egui::{Color32, CornerRadius, FontId, Frame, Margin, Sense, Stroke, StrokeKind, pos2, vec2};

use crate::tool::{SmokeColorConfig, TRACER_SWATCHES, rainbow_rgb_u8};
use crate::ui::icons::{self, Icon};
use crate::ui::theme::{Palette, font_semibold};

/// Shared modern color picker supporting full-width swatches, custom RGB/HSV, and dynamic Rainbow.
/// Returns the edited config when the user changed it.
pub fn draw_smoke_color_picker(
    ui: &mut egui::Ui,
    pal: Palette,
    color: SmokeColorConfig,
    time_sec: f32,
) -> Option<SmokeColorConfig> {
    let mut edited = color;
    let mut changed = false;
    let avail_w = ui.available_width();

    // Row 1: 6 preset swatches evenly spaced from left edge to right edge
    let n = TRACER_SWATCHES.len() as f32;
    let sw_sz = 24.0;
    let sw_gap = ((avail_w - n * sw_sz) / (n - 1.0).max(1.0)).max(4.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = sw_gap;
        for sw in TRACER_SWATCHES {
            let c = Color32::from_rgb(sw.rgb[0], sw.rgb[1], sw.rgb[2]);
            let selected = !color.rainbow && color.rgb == sw.rgb;
            let (r, resp) = ui.allocate_exact_size(vec2(sw_sz, sw_sz), Sense::click());
            let painter = ui.painter();
            if selected {
                painter.circle_stroke(r.center(), 11.0, Stroke::new(2.0, pal.text));
            } else if resp.hovered() {
                painter.circle_stroke(r.center(), 11.0, Stroke::new(1.5, pal.hairline_strong));
            }
            painter.circle_filled(r.center(), 8.5, c);
            if resp.on_hover_text(sw.name).clicked() {
                edited.rgb = sw.rgb;
                edited.rainbow = false;
                changed = true;
            }
        }
    });

    // Row 2: Two flush, equal-width, equal-height (30px) controls: [Custom RGB] | [Rainbow]
    let row_gap = 6.0;
    let half_w = ((avail_w - row_gap) * 0.5).max(80.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = row_gap;

        // Left half: Custom RGB/HSV picker capsule (flush left, vertically centered)
        Frame::NONE
            .fill(pal.pane_alt)
            .stroke(Stroke::new(1.0, pal.hairline))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::symmetric(8, 3))
            .show(ui, |ui| {
                ui.set_min_size(vec2(half_w - 16.0, 24.0));
                ui.set_max_size(vec2(half_w - 16.0, 24.0));
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let mut srgb = color.rgb;
                    let picker_resp = egui::color_picker::color_edit_button_srgb(ui, &mut srgb);
                    if picker_resp.changed() {
                        edited.rgb = srgb;
                        edited.rainbow = false;
                        changed = true;
                    }
                    picker_resp.on_hover_text("Pick custom RGB / HSV smoke color");
                    ui.label(
                        egui::RichText::new("Custom")
                            .size(12.0)
                            .color(if !color.rainbow { pal.text } else { pal.muted }),
                    );
                });
            });

        // Right half: Rainbow toggle pill (flush right, centered icon + text)
        let rb_rgb = rainbow_rgb_u8(time_sec);
        let rb_col = Color32::from_rgb(rb_rgb[0], rb_rgb[1], rb_rgb[2]);
        let active = color.rainbow;
        let (r, resp) = ui.allocate_exact_size(vec2(half_w, 30.0), Sense::click());
        let painter = ui.painter();
        let fill = if active {
            Color32::from_rgba_unmultiplied(rb_col.r(), rb_col.g(), rb_col.b(), 34)
        } else if resp.hovered() {
            pal.hover
        } else {
            pal.pane_alt
        };
        let stroke = if active {
            Color32::from_rgba_unmultiplied(rb_col.r(), rb_col.g(), rb_col.b(), 155)
        } else if resp.hovered() {
            pal.hairline_strong
        } else {
            pal.hairline
        };
        let fg = if active {
            rb_col
        } else if resp.hovered() {
            pal.text
        } else {
            pal.muted
        };
        painter.rect_filled(r, CornerRadius::same(6), fill);
        painter.rect_stroke(
            r,
            CornerRadius::same(6),
            Stroke::new(1.0, stroke),
            StrokeKind::Inside,
        );

        let font = if active {
            font_semibold(12.0)
        } else {
            FontId::proportional(12.0)
        };
        let galley = painter.layout_no_wrap("Rainbow".to_owned(), font, fg);
        let icon_sz = 14.0;
        let gap = 6.0;
        let total_w = icon_sz + gap + galley.size().x;
        let x0 = r.center().x - total_w * 0.5;
        icons::paint_icon(
            painter,
            pos2(x0 + icon_sz * 0.5, r.center().y),
            icon_sz,
            Icon::Rainbow,
            fg,
        );
        painter.galley(
            pos2(x0 + icon_sz + gap, r.center().y - galley.size().y * 0.5),
            galley,
            fg,
        );

        if resp
            .on_hover_text("Cycle smoothly through full spectrum over time")
            .clicked()
        {
            edited.rainbow = !edited.rainbow;
            changed = true;
        }
    });

    changed.then_some(edited)
}
