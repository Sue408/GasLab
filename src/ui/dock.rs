use egui::{
    Align, Align2, Area, Color32, Context, CornerRadius, FontId, Frame, Id, Layout, Margin, Order,
    RichText, Sense, Stroke, StrokeKind, pos2, vec2,
};

use crate::config::SolverMode;
use crate::layout::WorkspaceLayout;
use crate::tool::ToolKind;
use crate::ui::icons::{self, Icon};
use crate::ui::state::{UiAction, UiState};
use crate::ui::theme::Palette;

/// Full-width docked CFD status bar at the bottom of the workbench:
/// left = live global flow telemetry, right = live cursor physics probe + Clean View tag.
#[allow(clippy::too_many_arguments)]
pub fn draw_status_bar(
    ctx: &Context,
    layout: &WorkspaceLayout,
    solver_mode: SolverMode,
    telemetry_text: &str,
    probe_text: Option<&str>,
    clean_view: bool,
    pal: Palette,
) {
    let rect = layout.status_bar.to_egui();
    let dot_col = if solver_mode == SolverMode::Compressible {
        pal.mach
    } else {
        pal.accent
    };

    Area::new(Id::unique("bottom_status_bar"))
        .fixed_pos(rect.min)
        .order(Order::Middle)
        .interactable(false)
        .show(ctx, |ui| {
            ui.set_min_size(rect.size());
            ui.set_max_size(rect.size());
            let painter = ui.painter();
            painter.rect_filled(rect, CornerRadius::ZERO, pal.dock);
            painter.line_segment(
                [
                    pos2(rect.min.x, rect.min.y + 0.5),
                    pos2(rect.max.x, rect.min.y + 0.5),
                ],
                Stroke::new(1.0, pal.hairline),
            );

            Frame::NONE
                .inner_margin(Margin::symmetric(10, 0))
                .show(ui, |ui| {
                    ui.set_min_size(vec2(rect.width() - 20.0, rect.height()));
                    ui.horizontal_centered(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let (dr, _) = ui.allocate_exact_size(vec2(7.0, 7.0), Sense::hover());
                        ui.painter().circle_filled(dr.center(), 2.8, dot_col);
                        ui.add(
                            egui::Label::new(
                                RichText::new(telemetry_text)
                                    .monospace()
                                    .size(11.0)
                                    .color(pal.muted),
                            )
                            .wrap_mode(egui::TextWrapMode::Extend),
                        );

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 12.0;
                            if clean_view {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new("CLEAN VIEW · O")
                                            .monospace()
                                            .size(10.5)
                                            .color(dot_col),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                            }
                            if let Some(probe) = probe_text {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(probe).monospace().size(11.0).color(pal.text),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                            } else if rect.width() >= 680.0 {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new("Hover viewport to probe")
                                            .monospace()
                                            .size(10.5)
                                            .color(pal.faint),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                            }
                        });
                    });
                });
        });
}

/// Docked left vertical CFD tool rail (Blender / Houdini style):
/// 6 tool icons + Clear popover trigger + Undo button, zero floating shadows.
#[allow(clippy::too_many_arguments)]
pub fn draw_tool_rail(
    ctx: &Context,
    layout: &WorkspaceLayout,
    active_tool: ToolKind,
    solver_mode: SolverMode,
    ui_state: &UiState,
    can_undo: bool,
    pal: Palette,
    actions: &mut Vec<UiAction>,
) {
    let rect = layout.tool_rail.to_egui();
    let is_comp = solver_mode == SolverMode::Compressible;
    let act_fill = if is_comp {
        pal.mach_soft
    } else {
        pal.accent_soft
    };
    let act_fg = if is_comp { pal.mach } else { pal.accent };
    let mut clear_btn_pos = pos2(rect.max.x + 6.0, rect.min.y + 240.0);

    Area::new(Id::unique("left_tool_rail"))
        .fixed_pos(rect.min)
        .order(Order::Middle)
        .show(ctx, |ui| {
            ui.set_min_size(rect.size());
            ui.set_max_size(rect.size());

            {
                let painter = ui.painter();
                painter.rect_filled(rect, CornerRadius::ZERO, pal.dock);
                painter.line_segment(
                    [
                        pos2(rect.max.x - 0.5, rect.min.y),
                        pos2(rect.max.x - 0.5, rect.max.y),
                    ],
                    Stroke::new(1.0, pal.hairline),
                );
            }

            Frame::NONE
                .inner_margin(Margin::symmetric(4, 6))
                .show(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        ui.spacing_mut().item_spacing.y = 4.0;

                        for (idx, &tool) in ToolKind::ALL.iter().enumerate() {
                            // Subtle dividers separate: Select | Fluid Brushes | Scene Authoring
                            if idx == 1 || idx == 4 {
                                let (div_r, _) =
                                    ui.allocate_exact_size(vec2(22.0, 6.0), Sense::hover());
                                ui.painter().line_segment(
                                    [
                                        pos2(div_r.min.x, div_r.center().y),
                                        pos2(div_r.max.x, div_r.center().y),
                                    ],
                                    Stroke::new(1.0, pal.hairline),
                                );
                            }
                            let active = tool == active_tool;
                            let (r, resp) =
                                ui.allocate_exact_size(vec2(34.0, 34.0), Sense::click());
                            let painter = ui.painter();
                            let fill = if active {
                                act_fill
                            } else if resp.hovered() {
                                pal.hover
                            } else {
                                Color32::TRANSPARENT
                            };
                            let fg = if active {
                                act_fg
                            } else if resp.hovered() {
                                pal.text
                            } else {
                                pal.muted
                            };
                            painter.rect_filled(r, CornerRadius::same(3), fill);
                            if active {
                                painter.line_segment(
                                    [
                                        pos2(rect.min.x + 1.0, r.min.y + 4.0),
                                        pos2(rect.min.x + 1.0, r.max.y - 4.0),
                                    ],
                                    Stroke::new(2.0, act_fg),
                                );
                            }
                            icons::paint_icon(painter, r.center(), 17.0, Icon::for_tool(tool), fg);
                            if resp
                                .on_hover_text(format!("{} ({})", tool.title(), tool.key_label()))
                                .clicked()
                            {
                                actions.push(UiAction::SelectTool(tool));
                            }
                        }

                        // Horizontal hairline divider
                        let (div_r, _) = ui.allocate_exact_size(vec2(26.0, 10.0), Sense::hover());
                        ui.painter().line_segment(
                            [
                                pos2(div_r.min.x, div_r.center().y),
                                pos2(div_r.max.x, div_r.center().y),
                            ],
                            Stroke::new(1.0, pal.hairline_strong),
                        );

                        // Clear popover trigger
                        let (cr, cresp) = ui.allocate_exact_size(vec2(34.0, 34.0), Sense::click());
                        let painter = ui.painter();
                        let cfill = if ui_state.clear_menu_open {
                            pal.accent_soft
                        } else if cresp.hovered() {
                            pal.hover
                        } else {
                            Color32::TRANSPARENT
                        };
                        let cfg = if ui_state.clear_menu_open {
                            pal.accent
                        } else if cresp.hovered() {
                            pal.text
                        } else {
                            pal.muted
                        };
                        painter.rect_filled(cr, CornerRadius::same(3), cfill);
                        if ui_state.clear_menu_open {
                            painter.rect_stroke(
                                cr,
                                CornerRadius::same(3),
                                Stroke::new(1.0, pal.accent_stroke),
                                StrokeKind::Inside,
                            );
                        }
                        icons::paint_icon(painter, cr.center(), 16.0, Icon::Eraser, cfg);
                        clear_btn_pos = pos2(rect.max.x + 4.0, cr.min.y);
                        if cresp
                            .on_hover_text("Clear fields or scene objects (F/C/V/H/X/B/E)")
                            .clicked()
                        {
                            actions.push(UiAction::ToggleClearMenu);
                        }

                        // Undo button
                        let (ur, uresp) = ui.allocate_exact_size(
                            vec2(34.0, 34.0),
                            if can_undo {
                                Sense::click()
                            } else {
                                Sense::hover()
                            },
                        );
                        if can_undo && uresp.hovered() {
                            ui.painter()
                                .rect_filled(ur, CornerRadius::same(3), pal.hover);
                        }
                        let ucol = if !can_undo {
                            pal.hairline_strong
                        } else if uresp.hovered() {
                            pal.text
                        } else {
                            pal.muted
                        };
                        icons::paint_icon(ui.painter(), ur.center(), 16.0, Icon::Undo, ucol);
                        if uresp.on_hover_text("Undo scene edit (Ctrl+Z)").clicked() && can_undo {
                            actions.push(UiAction::Undo);
                        }
                    });
                });
        });

    // Clear popover: opens crisply to the right of the left tool rail.
    if ui_state.clear_menu_open {
        let shadow = Palette::floating_shadow();
        Area::new(Id::unique("clear_menu_popover"))
            .fixed_pos(clear_btn_pos)
            .pivot(Align2::LEFT_TOP)
            .order(Order::Foreground)
            .show(ctx, |ui| {
                Frame::NONE
                    .fill(pal.pane)
                    .stroke(Stroke::new(1.0, pal.hairline_strong))
                    .corner_radius(CornerRadius::same(4))
                    .shadow(shadow)
                    .inner_margin(Margin::same(5))
                    .show(ui, |ui| {
                        ui.set_min_width(214.0);
                        ui.set_max_width(214.0);
                        ui.spacing_mut().item_spacing.y = 2.0;
                        let items: [(&str, &str, UiAction); 7] = [
                            ("Reset all fields", "F", UiAction::ClearAllFields),
                            ("Clear smoke & fuel", "C", UiAction::ClearTracer),
                            ("Reset flow & pressure", "V", UiAction::ClearFlow),
                            (
                                if is_comp {
                                    "Reset flow & ambient"
                                } else {
                                    "Clear temperature"
                                },
                                "H",
                                UiAction::ClearTemperature,
                            ),
                            ("Clear obstacles", "X", UiAction::ClearSolids),
                            ("Reset boundaries", "B", UiAction::ResetBoundaries),
                            ("Clear emitters", "E", UiAction::ClearEmitters),
                        ];
                        for (idx, (label, key, act)) in items.into_iter().enumerate() {
                            if idx == 1 || idx == 4 {
                                let (sep_r, _) = ui.allocate_exact_size(
                                    vec2(ui.available_width(), 5.0),
                                    Sense::hover(),
                                );
                                ui.painter().line_segment(
                                    [
                                        pos2(sep_r.min.x + 6.0, sep_r.center().y),
                                        pos2(sep_r.max.x - 6.0, sep_r.center().y),
                                    ],
                                    Stroke::new(1.0, pal.hairline),
                                );
                            }
                            let (r, resp) = ui.allocate_exact_size(
                                vec2(ui.available_width(), 28.0),
                                Sense::click(),
                            );
                            let painter = ui.painter();
                            if resp.hovered() {
                                painter.rect_filled(r, CornerRadius::same(3), pal.hover);
                            }
                            painter.text(
                                pos2(r.min.x + 8.0, r.center().y),
                                Align2::LEFT_CENTER,
                                label,
                                FontId::proportional(12.0),
                                pal.text,
                            );
                            let key_rect = egui::Rect::from_center_size(
                                pos2(r.max.x - 15.0, r.center().y),
                                vec2(19.0, 19.0),
                            );
                            painter.rect_filled(key_rect, CornerRadius::same(3), pal.surface);
                            painter.rect_stroke(
                                key_rect,
                                CornerRadius::same(3),
                                Stroke::new(1.0, pal.hairline),
                                StrokeKind::Inside,
                            );
                            painter.text(
                                key_rect.center(),
                                Align2::CENTER_CENTER,
                                key,
                                FontId::monospace(10.5),
                                pal.muted,
                            );
                            if resp.clicked() {
                                actions.push(act);
                                actions.push(UiAction::ClosePopovers);
                            }
                        }
                    });
            });
    }
}
