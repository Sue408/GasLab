use egui::{
    Align, Align2, Area, Color32, Context, CornerRadius, FontId, Frame, Id, Layout, Margin, Order,
    RichText, Sense, Shadow, Stroke, StrokeKind, pos2, vec2,
};

use crate::config::SolverMode;
use crate::layout::WorkspaceLayout;
use crate::tool::ToolKind;
use crate::ui::icons;
use crate::ui::state::{UiAction, UiState, UiTheme};
use crate::ui::theme::Palette;

fn dock_short_name(tool: ToolKind) -> &'static str {
    match tool {
        ToolKind::Tracer => "Smoke",
        ToolKind::Stir => "Stir",
        ToolKind::Temperature => "Heat",
        ToolKind::Solid => "Obstacle",
        ToolKind::Boundary => "Vent",
        ToolKind::Emitter => "Emitter",
    }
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
    let shadow = match ui_state.theme {
        UiTheme::Light => Shadow {
            offset: [0, 6],
            blur: 18,
            spread: 0,
            color: Color32::from_rgba_unmultiplied_const(24, 24, 27, 26),
        },
        UiTheme::Dark => Shadow {
            offset: [0, 8],
            blur: 22,
            spread: 0,
            color: Color32::from_rgba_unmultiplied_const(0, 0, 0, 128),
        },
    };
    let compact = layout.center_stage.w < 540.0;

    let mut clear_btn_pos = anchor;

    Area::new(Id::unique("floating_tool_dock"))
        .fixed_pos(anchor)
        .pivot(Align2::CENTER_BOTTOM)
        .order(Order::Middle)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(pal.dock)
                .stroke(Stroke::new(1.0, pal.hairline_strong))
                .corner_radius(CornerRadius::same(12))
                .shadow(shadow)
                .inner_margin(Margin::symmetric(6, 5))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        for tool in ToolKind::ALL {
                            let active = tool == active_tool;
                            let w = if compact { 34.0 } else { 78.0 };
                            let (r, resp) = ui.allocate_exact_size(vec2(w, 30.0), Sense::click());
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
                            if compact {
                                icons::draw_tool_icon(painter, r.center(), tool, fg);
                            } else {
                                icons::draw_tool_icon(
                                    painter,
                                    pos2(r.min.x + 15.0, r.center().y),
                                    tool,
                                    fg,
                                );
                                painter.text(
                                    pos2(r.min.x + 28.0, r.center().y),
                                    Align2::LEFT_CENTER,
                                    dock_short_name(tool),
                                    FontId::proportional(11.5),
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
                        let (div_r, _) = ui.allocate_exact_size(vec2(7.0, 22.0), Sense::hover());
                        ui.painter().line_segment(
                            [
                                pos2(div_r.center().x, div_r.min.y + 2.0),
                                pos2(div_r.center().x, div_r.max.y - 2.0),
                            ],
                            Stroke::new(1.0, pal.hairline_strong),
                        );

                        // Collapsed Clear menu trigger
                        let clear_w = if compact { 46.0 } else { 58.0 };
                        let (cr, cresp) =
                            ui.allocate_exact_size(vec2(clear_w, 30.0), Sense::click());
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
                        painter.text(
                            cr.center(),
                            Align2::CENTER_CENTER,
                            "Clear ▴",
                            FontId::proportional(11.5),
                            cfg,
                        );
                        clear_btn_pos = pos2(cr.max.x, cr.min.y - 8.0);
                        if cresp
                            .on_hover_text("Clear specific fields or scene objects")
                            .clicked()
                        {
                            actions.push(UiAction::ToggleClearMenu);
                        }

                        // Undo button (Ctrl+Z)
                        let (ur, uresp) = ui.allocate_exact_size(
                            vec2(30.0, 30.0),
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
                        icons::draw_reset_icon(ui.painter(), ur.center(), ucol);
                        if uresp.on_hover_text("Undo scene edit (Ctrl+Z)").clicked() && can_undo {
                            actions.push(UiAction::Undo);
                        }
                    });
                });
        });

    if ui_state.clear_menu_open {
        Area::new(Id::unique("clear_menu_popover"))
            .fixed_pos(clear_btn_pos)
            .pivot(Align2::RIGHT_BOTTOM)
            .order(Order::Foreground)
            .show(ctx, |ui| {
                Frame::NONE
                    .fill(pal.pane)
                    .stroke(Stroke::new(1.0, pal.hairline_strong))
                    .corner_radius(CornerRadius::same(8))
                    .shadow(shadow)
                    .inner_margin(Margin::same(5))
                    .show(ui, |ui| {
                        ui.set_min_width(184.0);
                        ui.set_max_width(184.0);
                        ui.spacing_mut().item_spacing.y = 2.0;
                        let items: [(&str, &str, UiAction); 6] = [
                            ("Clear smoke & fuel", "C", UiAction::ClearTracer),
                            ("Reset flow & pressure", "V", UiAction::ClearFlow),
                            ("Clear temperature", "H", UiAction::ClearTemperature),
                            ("Clear obstacles", "X", UiAction::ClearSolids),
                            ("Reset boundaries", "B", UiAction::ResetBoundaries),
                            ("Clear emitters", "E", UiAction::ClearEmitters),
                        ];
                        for (label, key, act) in items {
                            let (r, resp) = ui.allocate_exact_size(
                                vec2(ui.available_width(), 26.0),
                                Sense::click(),
                            );
                            if resp.hovered() {
                                ui.painter()
                                    .rect_filled(r, CornerRadius::same(4), pal.hover);
                            }
                            ui.scope_builder(egui::UiBuilder::new().max_rect(r), |ui| {
                                ui.horizontal_centered(|ui| {
                                    ui.add_space(6.0);
                                    ui.label(RichText::new(label).size(11.5).color(pal.text));
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.add_space(6.0);
                                        ui.label(
                                            RichText::new(key)
                                                .monospace()
                                                .size(10.5)
                                                .color(pal.faint),
                                        );
                                    });
                                });
                            });
                            if resp.clicked() {
                                actions.push(act);
                                actions.push(UiAction::ClosePopovers);
                            }
                        }
                    });
            });
    }
}
