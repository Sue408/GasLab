use egui::{
    Align, Area, Color32, Context, CornerRadius, Frame, Id, Layout, Margin, Order, RichText,
    ScrollArea, Sense, Shadow, Stroke, pos2, vec2,
};

use crate::layout::WorkspaceLayout;
use crate::presets::PresetId;
use crate::ui::icons;
use crate::ui::state::{UiAction, UiTheme};
use crate::ui::theme::Palette;
use crate::ui::widgets::icon_btn;

/// Modeless topbar popover for switching experiment presets without dimming the canvas.
pub fn draw_presets_popover(
    ctx: &Context,
    layout: &WorkspaceLayout,
    anchor_x: f32,
    active_preset: Option<PresetId>,
    theme: UiTheme,
    pal: Palette,
    actions: &mut Vec<UiAction>,
) {
    let pop_w = 312.0_f32.min(layout.screen_pt[0] - 24.0);
    let x = anchor_x.clamp(8.0, (layout.screen_pt[0] - pop_w - 8.0).max(8.0));
    let y = layout.topbar.bottom() + 4.0;
    let max_h = (layout.screen_pt[1] - y - 24.0).max(200.0);

    let shadow = match theme {
        UiTheme::Light => Shadow {
            offset: [0, 8],
            blur: 24,
            spread: 0,
            color: Color32::from_rgba_unmultiplied_const(24, 24, 27, 28),
        },
        UiTheme::Dark => Shadow {
            offset: [0, 10],
            blur: 28,
            spread: 0,
            color: Color32::from_rgba_unmultiplied_const(0, 0, 0, 140),
        },
    };

    Area::new(Id::unique("presets_popover"))
        .fixed_pos(pos2(x, y))
        .order(Order::Foreground)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(pal.pane)
                .stroke(Stroke::new(1.0, pal.hairline_strong))
                .corner_radius(CornerRadius::same(8))
                .shadow(shadow)
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    let inner_w = pop_w - 20.0;
                    ui.set_min_width(inner_w);
                    ui.set_max_width(inner_w);
                    ui.set_max_height(max_h);

                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Experiments · P")
                                .size(12.0)
                                .strong()
                                .color(pal.text),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if icon_btn(
                                ui,
                                pal,
                                vec2(22.0, 22.0),
                                false,
                                "Close (Esc)",
                                icons::draw_close_icon,
                            ) {
                                actions.push(UiAction::ClosePopovers);
                            }
                        });
                    });

                    ui.add_space(4.0);
                    let (div, _) = ui.allocate_exact_size(vec2(inner_w, 1.0), Sense::hover());
                    ui.painter()
                        .rect_filled(div, CornerRadius::ZERO, pal.hairline);
                    ui.add_space(4.0);

                    ScrollArea::vertical().show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 3.0;
                        for id in PresetId::ALL {
                            let is_active = active_preset == Some(id);
                            let is_sup = id.is_supersonic();
                            let active_fill = if is_sup {
                                pal.mach_soft
                            } else {
                                pal.accent_soft
                            };
                            let active_col = if is_sup { pal.mach } else { pal.accent };

                            let resp = Frame::NONE
                                .fill(if is_active {
                                    active_fill
                                } else {
                                    Color32::TRANSPARENT
                                })
                                .corner_radius(CornerRadius::same(5))
                                .inner_margin(Margin::symmetric(8, 6))
                                .show(ui, |ui| {
                                    ui.set_min_width(inner_w - 16.0);
                                    ui.set_max_width(inner_w - 16.0);
                                    ui.vertical(|ui| {
                                        ui.spacing_mut().item_spacing.y = 1.5;
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(id.title())
                                                    .size(12.0)
                                                    .strong()
                                                    .color(if is_active {
                                                        active_col
                                                    } else {
                                                        pal.text
                                                    }),
                                            );
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    let tag = if is_sup {
                                                        "SUPERSONIC"
                                                    } else {
                                                        "LOW-MACH"
                                                    };
                                                    let tag_col =
                                                        if is_sup { pal.mach } else { pal.faint };
                                                    ui.label(
                                                        RichText::new(tag)
                                                            .monospace()
                                                            .size(9.0)
                                                            .color(tag_col),
                                                    );
                                                },
                                            );
                                        });
                                        ui.label(
                                            RichText::new(id.subtitle())
                                                .size(10.5)
                                                .color(pal.muted),
                                        );
                                    });
                                })
                                .response
                                .interact(Sense::click());
                            if resp.hovered() && !is_active {
                                ui.painter().rect_stroke(
                                    resp.rect,
                                    CornerRadius::same(5),
                                    Stroke::new(1.0, pal.hairline_strong),
                                    egui::StrokeKind::Inside,
                                );
                            }
                            if resp.clicked() {
                                actions.push(UiAction::LoadPreset(id));
                            }
                        }
                    });
                });
        });
}
