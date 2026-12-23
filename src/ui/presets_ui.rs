use crate::layout::WorkspaceLayout;
use crate::presets::PresetId;
use crate::ui::widgets::icon_button;
use crate::ui::{UiAction, icons, theme};
use egui::{
    Align, Area, Context, CornerRadius, Frame, Id, Layout, Margin, Order, RichText, Sense, Stroke,
    pos2, vec2,
};

pub fn draw_presets_drawer(
    ctx: &Context,
    layout: &WorkspaceLayout,
    active_preset: Option<PresetId>,
    actions: &mut Vec<UiAction>,
) {
    let screen = egui::Rect::from_min_size(
        pos2(0.0, 0.0),
        vec2(layout.screen_pt[0], layout.screen_pt[1]),
    );
    let drawer_w = 326.0_f32.min(layout.screen_pt[0] - 24.0);
    let drawer_pos = pos2(screen.max.x - drawer_w - 14.0, layout.topbar.bottom() + 4.0);
    let max_h = (screen.height() - layout.topbar.bottom() - 24.0).max(200.0);

    Area::new(Id::unique("presets_scrim"))
        .fixed_pos(screen.min)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            let resp = ui.allocate_rect(screen, Sense::click());
            ui.painter()
                .rect_filled(screen, CornerRadius::ZERO, theme::SCRIM);
            if resp.clicked() {
                actions.push(UiAction::ClosePresetsDrawer);
            }
        });

    Area::new(Id::unique("presets_drawer"))
        .fixed_pos(drawer_pos)
        .order(Order::Tooltip)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(theme::BG_DRAWER)
                .stroke(Stroke::new(1.0, theme::LINE_STRONG))
                .corner_radius(CornerRadius::same(16))
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    let inner_w = drawer_w - 28.0;
                    ui.set_min_width(inner_w);
                    ui.set_max_width(inner_w);
                    ui.set_max_height(max_h);

                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new("SCENES · P")
                                    .monospace()
                                    .size(9.0)
                                    .color(theme::FAINT),
                            );
                            ui.label(
                                RichText::new("Presets")
                                    .size(15.5)
                                    .strong()
                                    .color(theme::TEXT),
                            );
                        });
                        ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
                            if icon_button(ui, vec2(28.0, 28.0), 8, "Close (Esc)", |p, c, fg| {
                                icons::draw_close_icon(p, c, fg);
                            }) {
                                actions.push(UiAction::ClosePresetsDrawer);
                            }
                        });
                    });

                    ui.add_space(8.0);
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 6.0;
                        for id in PresetId::ALL {
                            let is_active = active_preset == Some(id);
                            let fill = if is_active {
                                theme::ACCENT_DIM
                            } else {
                                theme::BG_BUTTON
                            };
                            let stroke = if is_active {
                                Stroke::new(1.0, theme::ACCENT_STROKE)
                            } else {
                                Stroke::new(1.0, theme::LINE)
                            };
                            let resp = Frame::NONE
                                .fill(fill)
                                .stroke(stroke)
                                .corner_radius(CornerRadius::same(11))
                                .inner_margin(Margin::symmetric(11, 8))
                                .show(ui, |ui| {
                                    ui.set_min_width(inner_w - 22.0);
                                    ui.set_max_width(inner_w - 22.0);
                                    ui.vertical(|ui| {
                                        ui.spacing_mut().item_spacing.y = 2.0;
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(id.title())
                                                    .size(12.5)
                                                    .strong()
                                                    .color(if is_active {
                                                        theme::ACCENT
                                                    } else {
                                                        theme::TEXT
                                                    }),
                                            );
                                            if id.is_supersonic() {
                                                ui.label(
                                                    RichText::new("EULER")
                                                        .monospace()
                                                        .size(8.5)
                                                        .color(egui::Color32::from_rgb(
                                                            246, 189, 79,
                                                        )),
                                                );
                                            }
                                        });
                                        ui.label(
                                            RichText::new(id.subtitle())
                                                .size(10.0)
                                                .color(theme::MUTED),
                                        );
                                    });
                                })
                                .response
                                .interact(Sense::click());
                            if resp.clicked() {
                                actions.push(UiAction::LoadPreset(id));
                            }
                        }
                    });
                });
        });
}
