mod diag;
mod icons;
mod inspector;
mod overlays;
mod panels;
mod presets_ui;
pub mod theme;
mod tune;
mod widgets;

use crate::config::{SimConfig, SolverMode, ViewLayoutState};
use crate::fluid::emitter::EmitterGpu;
use crate::fluid::fields::SimStats;
use crate::layout::WorkspaceLayout;
use crate::presets::PresetId;
use crate::scene::SceneObjects;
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
    ClearFlow,
    ClearTemperature,
    ClearSolids,
    ResetBoundaries,
    ClearEmitters,
    TogglePause,
    TogglePresetsDrawer,
    ClosePresetsDrawer,
    LoadPreset(PresetId),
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
    scene: &mut SceneObjects,
    emitter_preview: Option<EmitterGpu>,
    hovered_emitter: Option<usize>,
    stats: SimStats,
    tune_open: bool,
    presets_open: bool,
    active_preset: Option<PresetId>,
    fps: f32,
) -> UiOutput {
    let mut actions = Vec::new();

    overlays::draw_emitter_overlays(
        ctx,
        layout,
        &scene.emitters,
        emitter_preview,
        scene.selected_emitter_idx(),
        hovered_emitter,
        tool.active == ToolKind::Emitter,
    );
    draw_topbar(ctx, layout, sim, presets_open, fps, &mut actions);
    draw_tool_rail(ctx, layout, tool.active, &mut actions);
    draw_viewport_hud(ctx, layout, views, sim.solver_mode, &mut actions);
    panels::draw_context_card(ctx, layout, tool, scene, &mut actions);
    diag::draw_diag_rail(ctx, layout, views, sim.solver_mode, stats, &mut actions);

    if tune_open {
        tune::draw_tune_drawer(ctx, layout, sim, &mut actions);
    } else if presets_open {
        presets_ui::draw_presets_drawer(ctx, layout, active_preset, &mut actions);
    }

    let pointer_over_ui =
        ctx.is_pointer_over_egui() || ctx.egui_wants_pointer_input() || tune_open || presets_open;
    UiOutput {
        actions,
        pointer_over_ui,
    }
}

fn draw_topbar(
    ctx: &Context,
    layout: &WorkspaceLayout,
    sim: &mut SimConfig,
    presets_open: bool,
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
                            if ui
                                .add(tune_btn)
                                .on_hover_text("Tune parameters (T)")
                                .clicked()
                            {
                                actions.push(UiAction::ToggleTuneDrawer);
                            }

                            let preset_btn = Button::new(
                                RichText::new("Presets").size(11.5).color(if presets_open {
                                    theme::ACCENT
                                } else {
                                    theme::TEXT
                                }),
                            )
                            .fill(if presets_open {
                                theme::ACCENT_DIM
                            } else {
                                theme::BG_BUTTON
                            })
                            .stroke(Stroke::new(
                                1.0,
                                if presets_open {
                                    theme::ACCENT_STROKE
                                } else {
                                    theme::LINE
                                },
                            ))
                            .corner_radius(CornerRadius::same(10))
                            .min_size(vec2(72.0, 32.0));
                            if ui
                                .add(preset_btn)
                                .on_hover_text("Load preset scenes (P)")
                                .clicked()
                            {
                                actions.push(UiAction::TogglePresetsDrawer);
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

                            let is_comp = sim.solver_mode == SolverMode::Compressible;
                            let mode_lbl = if is_comp { "Supersonic" } else { "Incomp" };
                            let mode_col = if is_comp {
                                Color32::from_rgb(246, 189, 79)
                            } else {
                                theme::TEXT
                            };
                            let mode_btn =
                                Button::new(RichText::new(mode_lbl).size(11.0).color(mode_col))
                                    .fill(if is_comp {
                                        Color32::from_rgba_unmultiplied_const(246, 189, 79, 26)
                                    } else {
                                        theme::BG_BUTTON
                                    })
                                    .stroke(Stroke::new(
                                        1.0,
                                        if is_comp {
                                            Color32::from_rgba_unmultiplied_const(246, 189, 79, 130)
                                        } else {
                                            theme::LINE
                                        },
                                    ))
                                    .corner_radius(CornerRadius::same(10))
                                    .min_size(vec2(82.0, 32.0));
                            if ui
                                .add(mode_btn)
                                .on_hover_text(
                                    "Switch solver: Incompressible (MAC) <-> Supersonic (Euler)",
                                )
                                .clicked()
                            {
                                sim.solver_mode = if is_comp {
                                    SolverMode::Incompressible
                                } else {
                                    SolverMode::Compressible
                                };
                            }

                            if !layout.compact_topbar {
                                ui.add_space(6.0);
                                ui.label(
                                    RichText::new(format!("{:.0} FPS", fps))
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
                        let compact_h = rect.height() < 600.0;
                        let item_gap = if compact_h { 3.0 } else { 5.0 };
                        ui.spacing_mut().item_spacing.y = item_gap;
                        let btn_h = if compact_h { 34.0 } else { 42.0 };
                        let btn_size = vec2((rect.width() - 20.0).max(36.0), btn_h);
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
                            painter.rect_filled(r, CornerRadius::same(11), fill);
                            if active {
                                painter.rect_stroke(
                                    r,
                                    CornerRadius::same(11),
                                    Stroke::new(1.0, theme::ACCENT_STROKE),
                                    StrokeKind::Middle,
                                );
                            }
                            icons::draw_tool_icon(
                                painter,
                                pos2(r.center().x, r.min.y + btn_h * 0.37),
                                tool,
                                fg,
                            );
                            painter.text(
                                pos2(r.center().x, r.max.y - 8.0),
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

                        let clear_h = if compact_h { 32.0 } else { 36.0 };
                        let clear_size = vec2((rect.width() - 20.0).max(36.0), clear_h);
                        let clear_block_h = clear_size.y * 6.0 + item_gap * 6.0 + 18.0;
                        let remaining = (ui.available_height() - clear_block_h).max(4.0);
                        ui.add_space(remaining);
                        ui.separator();

                        type IconFn = fn(&egui::Painter, egui::Pos2, Color32);
                        let clear_items: [(&str, &str, UiAction, IconFn); 6] = [
                            (
                                "C",
                                "Clear tracer & fuel (C)",
                                UiAction::ClearTracer,
                                icons::draw_clear_tracer_icon,
                            ),
                            (
                                "V",
                                "Reset flow: velocity, pressure & vorticity (V)",
                                UiAction::ClearFlow,
                                icons::draw_clear_flow_icon,
                            ),
                            (
                                "H",
                                "Clear temperature (H)",
                                UiAction::ClearTemperature,
                                icons::draw_clear_temp_icon,
                            ),
                            (
                                "X",
                                "Clear obstacles (X)",
                                UiAction::ClearSolids,
                                icons::draw_clear_solids_icon,
                            ),
                            (
                                "B",
                                "Reset boundaries to closed walls (B)",
                                UiAction::ResetBoundaries,
                                icons::draw_reset_boundaries_icon,
                            ),
                            (
                                "E",
                                "Clear emitters (E)",
                                UiAction::ClearEmitters,
                                icons::draw_clear_emitters_icon,
                            ),
                        ];
                        ui.spacing_mut().item_spacing.y = item_gap;
                        for (key, tip, action, draw_icon) in clear_items {
                            let (cr, cresp) = ui.allocate_exact_size(clear_size, Sense::click());
                            let painter = ui.painter();
                            let fg = if cresp.hovered() {
                                theme::TEXT
                            } else {
                                theme::MUTED
                            };
                            if cresp.hovered() {
                                painter.rect_filled(cr, CornerRadius::same(11), theme::BG_BUTTON);
                            }
                            draw_icon(painter, pos2(cr.center().x, cr.min.y + clear_h * 0.37), fg);
                            painter.text(
                                pos2(cr.center().x, cr.max.y - 8.0),
                                Align2::CENTER_CENTER,
                                key,
                                FontId::monospace(9.5),
                                fg,
                            );
                            if cresp.on_hover_text(tip).clicked() {
                                actions.push(action);
                            }
                        }
                    });
                });
        });
}

fn draw_viewport_hud(
    ctx: &Context,
    layout: &WorkspaceLayout,
    views: &ViewLayoutState,
    solver_mode: SolverMode,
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
                            RichText::new(views.main.badge_label_for(solver_mode))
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
}
