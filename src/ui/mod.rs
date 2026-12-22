mod diag;
mod icons;
mod panels;
pub mod theme;

use crate::config::{SimConfig, ViewLayoutState};
use crate::fluid::fields::SimStats;
use crate::layout::WorkspaceLayout;
use crate::tool::{ToolKind, ToolState};
use egui::{
    Align, Align2, Area, Button, Color32, Context, CornerRadius, FontId, Frame, Id, Layout, Margin,
    Order, RichText, Sense, Stroke, StrokeKind, pos2, vec2,
};

#[derive(Debug, Clone, Copy)]
pub enum UiAction {
    SwapDiagSlot(usize),
    RestoreTracer,
    ClearTracer,
    TogglePause,
    SetSpeed(f32),
    ToggleTuneDrawer,
    CloseTuneDrawer,
    ToggleContextCard,
    SelectTool(ToolKind),
}

pub struct UiOutput {
    pub actions: Vec<UiAction>,
    pub pointer_over_ui: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn build_ui(
    ctx: &Context,
    layout: &WorkspaceLayout,
    sim: &mut SimConfig,
    views: &ViewLayoutState,
    tool: &mut ToolState,
    stats: SimStats,
    tune_open: bool,
    fps: f32,
) -> UiOutput {
    let mut actions = Vec::new();

    draw_topbar(ctx, layout, sim, fps, &mut actions);
    draw_tool_rail(ctx, layout, tool.active, &mut actions);
    draw_viewport_hud(ctx, layout, views, tool, &mut actions);
    panels::draw_context_card(ctx, layout, tool, &mut actions);
    diag::draw_diag_rail(ctx, layout, views, stats, &mut actions);

    if tune_open {
        panels::draw_tune_drawer(ctx, layout, sim, &mut actions);
    }

    let pointer_over_ui = ctx.is_pointer_over_egui() || ctx.egui_wants_pointer_input() || tune_open;
    UiOutput {
        actions,
        pointer_over_ui,
    }
}

fn draw_topbar(
    ctx: &Context,
    layout: &WorkspaceLayout,
    sim: &SimConfig,
    fps: f32,
    actions: &mut Vec<UiAction>,
) {
    let rect = layout.topbar.to_egui();
    Area::new(Id::unique("topbar"))
        .fixed_pos(rect.min)
        .order(Order::Middle)
        .show(ctx, |ui| {
            ui.set_min_size(rect.size());
            ui.set_max_size(rect.size());

            let pad_x = if layout.compact_topbar { 14 } else { 24 };
            Frame::NONE
                .inner_margin(Margin::symmetric(pad_x, 0))
                .show(ui, |ui| {
                    ui.set_min_size(vec2(rect.width() - (pad_x as f32 * 2.0), rect.height()));
                    ui.horizontal_centered(|ui| {
                        let (mark_rect, _) =
                            ui.allocate_exact_size(vec2(30.0, 30.0), Sense::hover());
                        let painter = ui.painter();
                        painter.rect_filled(
                            mark_rect,
                            CornerRadius::same(9),
                            Color32::from_rgb(17, 44, 48),
                        );
                        painter.rect_stroke(
                            mark_rect,
                            CornerRadius::same(9),
                            Stroke::new(1.0, theme::ACCENT_STROKE),
                            StrokeKind::Middle,
                        );
                        painter.text(
                            mark_rect.center(),
                            Align2::CENTER_CENTER,
                            "G",
                            FontId::monospace(14.0),
                            theme::ACCENT,
                        );

                        ui.add_space(4.0);
                        ui.vertical(|ui| {
                            ui.add_space(16.0);
                            ui.label(
                                RichText::new("GasLab")
                                    .size(15.0)
                                    .strong()
                                    .color(theme::TEXT),
                            );
                            if !layout.compact_topbar {
                                ui.label(
                                    RichText::new("GAS DYNAMICS PLAYGROUND")
                                        .size(9.5)
                                        .color(theme::FAINT),
                                );
                            }
                        });

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let tune_btn =
                                Button::new(RichText::new("Tune").size(11.5).color(theme::TEXT))
                                    .fill(theme::BG_BUTTON)
                                    .stroke(Stroke::new(1.0, theme::LINE))
                                    .corner_radius(CornerRadius::same(10))
                                    .min_size(vec2(62.0, 32.0));
                            if ui.add(tune_btn).clicked() {
                                actions.push(UiAction::ToggleTuneDrawer);
                            }

                            let pause_label = if sim.paused { "Resume" } else { "Pause" };
                            let pause_btn = Button::new(
                                RichText::new(pause_label)
                                    .size(11.5)
                                    .strong()
                                    .color(theme::ACCENT_TEXT),
                            )
                            .fill(theme::ACCENT)
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(10))
                            .min_size(vec2(72.0, 32.0));
                            if ui.add(pause_btn).clicked() {
                                actions.push(UiAction::TogglePause);
                            }

                            Frame::NONE
                                .fill(theme::BG_PILL)
                                .stroke(Stroke::new(1.0, theme::LINE))
                                .corner_radius(CornerRadius::same(10))
                                .inner_margin(Margin::same(3))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 2.0;
                                        for &(spd, label) in
                                            &[(4.0, "4x"), (2.0, "2x"), (1.0, "1x"), (0.5, "0.5x")]
                                        {
                                            let active = (sim.sim_speed - spd).abs() < 0.01;
                                            let btn = Button::new(
                                                RichText::new(label).monospace().size(10.5).color(
                                                    if active { theme::TEXT } else { theme::MUTED },
                                                ),
                                            )
                                            .fill(if active {
                                                theme::BG_BUTTON_ACTIVE
                                            } else {
                                                Color32::TRANSPARENT
                                            })
                                            .stroke(Stroke::NONE)
                                            .corner_radius(CornerRadius::same(7))
                                            .min_size(vec2(34.0, 24.0));
                                            if ui.add(btn).clicked() {
                                                actions.push(UiAction::SetSpeed(spd));
                                            }
                                        }
                                    });
                                });

                            if !layout.compact_topbar {
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(format!(
                                        "{:.1} FPS  {} Hz",
                                        fps,
                                        sim.effective_sim_hz()
                                    ))
                                    .monospace()
                                    .size(11.5)
                                    .color(theme::TEXT),
                                );
                                let dot_color = if sim.paused {
                                    theme::MUTED
                                } else {
                                    theme::ACCENT
                                };
                                let (dot_r, _) =
                                    ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                                ui.painter().circle_filled(dot_r.center(), 3.0, dot_color);
                            }
                        });
                    });
                });
        });

    if layout.diag_rail.is_some() {
        let center_x = layout.topbar.w * 0.5;
        Area::new(Id::unique("preset_pill"))
            .fixed_pos(pos2(center_x, layout.topbar.h * 0.5))
            .pivot(Align2::CENTER_CENTER)
            .interactable(false)
            .order(Order::Middle)
            .show(ctx, |ui| {
                Frame::NONE
                    .fill(theme::BG_PILL)
                    .stroke(Stroke::new(1.0, theme::LINE))
                    .corner_radius(CornerRadius::same(16))
                    .inner_margin(Margin::symmetric(12, 7))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 8.0;
                            ui.label(RichText::new("Scene").size(11.0).color(theme::MUTED));
                            ui.label(
                                RichText::new("Free Gas")
                                    .size(11.0)
                                    .strong()
                                    .color(theme::TEXT),
                            );
                            ui.label(RichText::new("|").size(11.0).color(theme::FAINT));
                            ui.label(
                                RichText::new(format!("VEL {}", sim.vel_grid))
                                    .monospace()
                                    .size(11.0)
                                    .color(theme::MUTED),
                            );
                            ui.label(RichText::new("|").size(11.0).color(theme::FAINT));
                            ui.label(
                                RichText::new(format!("TRACER {}", sim.tracer_grid))
                                    .monospace()
                                    .size(11.0)
                                    .color(theme::MUTED),
                            );
                        });
                    });
            });
    }
}

fn draw_tool_rail(
    ctx: &Context,
    layout: &WorkspaceLayout,
    active_tool: ToolKind,
    actions: &mut Vec<UiAction>,
) {
    let rect = layout.tool_rail.to_egui();
    Area::new(Id::unique("tool_rail"))
        .fixed_pos(rect.min)
        .order(Order::Middle)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(theme::BG_SURFACE)
                .stroke(Stroke::new(1.0, theme::LINE))
                .corner_radius(CornerRadius::same(16))
                .inner_margin(Margin::symmetric(8, 10))
                .show(ui, |ui| {
                    ui.set_min_size(vec2(rect.width() - 16.0, rect.height() - 20.0));
                    ui.set_max_size(vec2(rect.width() - 16.0, rect.height() - 20.0));

                    ui.vertical_centered(|ui| {
                        ui.spacing_mut().item_spacing.y = 8.0;
                        let btn_size = vec2((rect.width() - 20.0).max(36.0), 46.0);
                        for tool in ToolKind::ALL {
                            let active = tool == active_tool;
                            let fg = if active { theme::ACCENT } else { theme::MUTED };
                            let (r, resp) = ui.allocate_exact_size(btn_size, Sense::click());
                            let painter = ui.painter();
                            let fill = if active {
                                theme::ACCENT_DIM
                            } else if resp.hovered() {
                                theme::BG_BUTTON
                            } else {
                                Color32::TRANSPARENT
                            };
                            painter.rect_filled(r, CornerRadius::same(12), fill);
                            if active {
                                painter.rect_stroke(
                                    r,
                                    CornerRadius::same(12),
                                    Stroke::new(1.0, theme::ACCENT_STROKE),
                                    StrokeKind::Middle,
                                );
                            }
                            icons::draw_tool_icon(
                                painter,
                                pos2(r.center().x, r.min.y + 17.0),
                                tool,
                                fg,
                            );
                            painter.text(
                                pos2(r.center().x, r.max.y - 10.0),
                                Align2::CENTER_CENTER,
                                tool.key_label(),
                                FontId::monospace(9.5),
                                fg,
                            );

                            if resp
                                .on_hover_text(format!("{} ({})", tool.title(), tool.key_label()))
                                .clicked()
                            {
                                actions.push(UiAction::SelectTool(tool));
                            }
                        }

                        let remaining = (ui.available_height() - 62.0).max(8.0);
                        ui.add_space(remaining);
                        ui.separator();

                        let (cr, cresp) = ui.allocate_exact_size(btn_size, Sense::click());
                        let painter = ui.painter();
                        if cresp.hovered() {
                            painter.rect_filled(cr, CornerRadius::same(12), theme::BG_BUTTON);
                        }
                        icons::draw_clear_icon(
                            painter,
                            pos2(cr.center().x, cr.min.y + 17.0),
                            theme::MUTED,
                        );
                        painter.text(
                            pos2(cr.center().x, cr.max.y - 10.0),
                            Align2::CENTER_CENTER,
                            "C",
                            FontId::monospace(9.5),
                            theme::MUTED,
                        );
                        if cresp.on_hover_text("Clear tracer (C)").clicked() {
                            actions.push(UiAction::ClearTracer);
                        }
                    });
                });
        });
}

fn draw_viewport_hud(
    ctx: &Context,
    layout: &WorkspaceLayout,
    views: &ViewLayoutState,
    tool: &ToolState,
    actions: &mut Vec<UiAction>,
) {
    let sim_rect = layout.sim_viewport.to_egui();

    Area::new(Id::unique("view_badge"))
        .fixed_pos(pos2(sim_rect.min.x + 16.0, sim_rect.min.y + 14.0))
        .order(Order::Middle)
        .show(ctx, |ui| {
            let resp = Frame::NONE
                .fill(theme::BG_PILL)
                .stroke(Stroke::new(1.0, theme::LINE_STRONG))
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::symmetric(10, 5))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let (dot_r, _) = ui.allocate_exact_size(vec2(7.0, 7.0), Sense::hover());
                        ui.painter()
                            .circle_filled(dot_r.center(), 3.0, theme::ACCENT);
                        ui.label(
                            RichText::new(views.main.badge_label())
                                .monospace()
                                .size(10.5)
                                .color(theme::TEXT),
                        );
                    });
                })
                .response
                .interact(Sense::click());
            if resp.double_clicked() {
                actions.push(UiAction::RestoreTracer);
            }
            resp.on_hover_text("Double-click or press 0 to return to Tracer view");
        });

    Area::new(Id::unique("hint_pill"))
        .fixed_pos(pos2(sim_rect.center().x, sim_rect.max.y - 14.0))
        .pivot(Align2::CENTER_BOTTOM)
        .interactable(false)
        .order(Order::Middle)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(theme::BG_PILL)
                .stroke(Stroke::new(1.0, theme::LINE))
                .corner_radius(CornerRadius::same(16))
                .inner_margin(Margin::symmetric(14, 6))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(tool.active.bottom_hint())
                            .size(10.5)
                            .color(theme::MUTED),
                    );
                });
        });
}
