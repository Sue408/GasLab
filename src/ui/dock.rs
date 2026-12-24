use egui::{
    Align2, Area, Color32, Context, CornerRadius, FontId, Frame, Id, Margin, Order, Sense, Stroke,
    StrokeKind, pos2, vec2,
};

use crate::config::SolverMode;
use crate::layout::WorkspaceLayout;
use crate::tool::ToolKind;
use crate::ui::icons::{self, Icon};
use crate::ui::state::{UiAction, UiState};
use crate::ui::theme::{Palette, font_semibold};

/// Floating top Telemetry Strip positioned in the dark center-stage band above the sim viewport.
pub fn draw_telemetry_strip(
    ctx: &Context,
    layout: &WorkspaceLayout,
    solver_mode: SolverMode,
    telemetry_text: &str,
    pal: Palette,
) {
    if layout.compact_topbar || layout.center_stage.w < 300.0 {
        return;
    }
    let anchor = pos2(layout.telemetry_anchor[0], layout.telemetry_anchor[1]);
    let dot_col = if solver_mode == SolverMode::Compressible {
        pal.mach
    } else {
        pal.accent
    };
    Area::new(Id::unique("top_telemetry_strip"))
        .fixed_pos(anchor)
        .pivot(Align2::CENTER_CENTER)
        .order(Order::Middle)
        .interactable(false)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(pal.dock)
                .stroke(Stroke::new(1.0, pal.hairline_strong))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(14, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let (dr, _) = ui.allocate_exact_size(vec2(7.0, 7.0), Sense::hover());
                        ui.painter().circle_filled(dr.center(), 3.0, dot_col);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(telemetry_text)
                                    .monospace()
                                    .size(11.5)
                                    .color(pal.text),
                            )
                            .wrap_mode(egui::TextWrapMode::Extend),
                        );
                    });
                });
        });
}

#[allow(clippy::too_many_arguments)]
pub fn draw_floating_dock(
    ctx: &Context,
    layout: &WorkspaceLayout,
    active_tool: ToolKind,
    solver_mode: SolverMode,
    ui_state: &UiState,
    can_undo: bool,
    pal: Palette,
    actions: &mut Vec<UiAction>,
) {
    let anchor = pos2(layout.dock_anchor[0], layout.dock_anchor[1]);
    let is_comp = solver_mode == SolverMode::Compressible;
    let act_fill = if is_comp {
        pal.mach_soft
    } else {
        pal.accent_soft
    };
    let act_fg = if is_comp { pal.mach } else { pal.accent };
    let act_stroke = if is_comp {
        pal.mach_stroke
    } else {
        pal.accent_stroke
    };
    let shadow = Palette::floating_shadow();
    let compact = layout.center_stage.w < 720.0;

    let mut clear_btn_pos = anchor;

    Area::new(Id::unique("floating_tool_dock"))
        .fixed_pos(anchor)
        .pivot(Align2::CENTER_CENTER)
        .order(Order::Middle)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(pal.dock)
                .stroke(Stroke::new(1.0, pal.hairline_strong))
                .corner_radius(CornerRadius::same(14))
                .shadow(shadow)
                .inner_margin(Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        for tool in ToolKind::ALL {
                            let active = tool == active_tool;
                            let w = if compact { 38.0 } else { 88.0 };
                            let (r, resp) = ui.allocate_exact_size(vec2(w, 34.0), Sense::click());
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
                            painter.rect_filled(r, CornerRadius::same(8), fill);
                            if active {
                                painter.rect_stroke(
                                    r,
                                    CornerRadius::same(8),
                                    Stroke::new(1.0, act_stroke),
                                    StrokeKind::Inside,
                                );
                            }
                            let icon = Icon::for_tool(tool);
                            if compact {
                                icons::paint_icon(painter, r.center(), 17.0, icon, fg);
                            } else {
                                let font = if active {
                                    font_semibold(12.5)
                                } else {
                                    FontId::proportional(12.5)
                                };
                                let galley =
                                    painter.layout_no_wrap(tool.title().to_owned(), font, fg);
                                let icon_sz = 16.0;
                                let gap = 6.0;
                                let total_w = icon_sz + gap + galley.size().x;
                                let x0 = r.center().x - total_w * 0.5;
                                icons::paint_icon(
                                    painter,
                                    pos2(x0 + icon_sz * 0.5, r.center().y),
                                    icon_sz,
                                    icon,
                                    fg,
                                );
                                painter.galley(
                                    pos2(x0 + icon_sz + gap, r.center().y - galley.size().y * 0.5),
                                    galley,
                                    fg,
                                );
                            }
                            if resp
                                .on_hover_text(format!("{} ({})", tool.title(), tool.key_label()))
                                .clicked()
                            {
                                actions.push(UiAction::SelectTool(tool));
                            }
                        }

                        // Vertical hairline divider
                        let (div_r, _) = ui.allocate_exact_size(vec2(8.0, 24.0), Sense::hover());
                        ui.painter().line_segment(
                            [
                                pos2(div_r.center().x, div_r.min.y + 2.0),
                                pos2(div_r.center().x, div_r.max.y - 2.0),
                            ],
                            Stroke::new(1.0, pal.hairline_strong),
                        );

                        // Clear popover trigger (Lucide Eraser + Chevron, zero Unicode placeholders)
                        let clear_w = if compact { 38.0 } else { 86.0 };
                        let (cr, cresp) =
                            ui.allocate_exact_size(vec2(clear_w, 34.0), Sense::click());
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
                        painter.rect_filled(cr, CornerRadius::same(8), cfill);
                        if ui_state.clear_menu_open {
                            painter.rect_stroke(
                                cr,
                                CornerRadius::same(8),
                                Stroke::new(1.0, pal.accent_stroke),
                                StrokeKind::Inside,
                            );
                        }
                        if compact {
                            icons::paint_icon(painter, cr.center(), 16.0, Icon::Eraser, cfg);
                        } else {
                            let galley = painter.layout_no_wrap(
                                "Clear".to_owned(),
                                FontId::proportional(12.5),
                                cfg,
                            );
                            let icon_sz = 15.0;
                            let chev_sz = 13.0;
                            let total_w = icon_sz + 5.0 + galley.size().x + 4.0 + chev_sz;
                            let x0 = cr.center().x - total_w * 0.5;
                            icons::paint_icon(
                                painter,
                                pos2(x0 + icon_sz * 0.5, cr.center().y),
                                icon_sz,
                                Icon::Eraser,
                                cfg,
                            );
                            painter.galley(
                                pos2(x0 + icon_sz + 5.0, cr.center().y - galley.size().y * 0.5),
                                galley,
                                cfg,
                            );
                            let chev = if ui_state.clear_menu_open {
                                Icon::ChevronDown
                            } else {
                                Icon::ChevronUp
                            };
                            icons::paint_icon(
                                painter,
                                pos2(x0 + total_w - chev_sz * 0.5, cr.center().y),
                                chev_sz,
                                chev,
                                cfg,
                            );
                        }
                        clear_btn_pos = pos2(cr.max.x, cr.min.y - 10.0);
                        if cresp
                            .on_hover_text("Clear specific fields or scene objects")
                            .clicked()
                        {
                            actions.push(UiAction::ToggleClearMenu);
                        }

                        // Dedicated Undo button with Lucide Undo icon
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
                                .rect_filled(ur, CornerRadius::same(8), pal.hover);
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

    // Clear popover: all menu rows painted directly on the interactive rect (zero text selection capture!)
    if ui_state.clear_menu_open {
        Area::new(Id::unique("clear_menu_popover"))
            .fixed_pos(clear_btn_pos)
            .pivot(Align2::RIGHT_BOTTOM)
            .order(Order::Foreground)
            .show(ctx, |ui| {
                Frame::NONE
                    .fill(pal.pane)
                    .stroke(Stroke::new(1.0, pal.hairline_strong))
                    .corner_radius(CornerRadius::same(10))
                    .shadow(shadow)
                    .inner_margin(Margin::same(6))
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
                                        pos2(sep_r.min.x + 8.0, sep_r.center().y),
                                        pos2(sep_r.max.x - 8.0, sep_r.center().y),
                                    ],
                                    Stroke::new(1.0, pal.hairline),
                                );
                            }
                            let (r, resp) = ui.allocate_exact_size(
                                vec2(ui.available_width(), 32.0),
                                Sense::click(),
                            );
                            let painter = ui.painter();
                            if resp.hovered() {
                                painter.rect_filled(r, CornerRadius::same(6), pal.hover);
                            }
                            painter.text(
                                pos2(r.min.x + 10.0, r.center().y),
                                Align2::LEFT_CENTER,
                                label,
                                FontId::proportional(12.5),
                                pal.text,
                            );
                            let key_rect = egui::Rect::from_center_size(
                                pos2(r.max.x - 16.0, r.center().y),
                                vec2(20.0, 20.0),
                            );
                            painter.rect_filled(key_rect, CornerRadius::same(4), pal.surface);
                            painter.rect_stroke(
                                key_rect,
                                CornerRadius::same(4),
                                Stroke::new(1.0, pal.hairline),
                                StrokeKind::Inside,
                            );
                            painter.text(
                                key_rect.center(),
                                Align2::CENTER_CENTER,
                                key,
                                FontId::monospace(11.0),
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
