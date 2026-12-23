mod diag;
mod dock;
mod icons;
mod inspector;
mod overlays;
mod panels;
mod presets_ui;
pub mod state;
pub mod theme;
mod tune;
mod widgets;

use egui::{
    Align, Align2, Area, Button, Color32, Context, CornerRadius, FontId, Frame, Id, Layout, Margin,
    Order, RichText, Sense, Stroke, StrokeKind, pos2, vec2,
};

use crate::config::{SimConfig, SolverMode, ViewLayoutState};
use crate::fluid::emitter::EmitterGpu;
use crate::fluid::fields::SimStats;
use crate::layout::WorkspaceLayout;
use crate::presets::PresetId;
use crate::scene::SceneObjects;
use crate::tool::{ToolKind, ToolState};
use crate::ui::state::{RightTab, UiState, UiTheme};
use crate::ui::theme::Palette;
use crate::ui::widgets::icon_btn;

pub use crate::ui::state::UiAction;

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
    ui_state: &UiState,
    emitter_preview: Option<EmitterGpu>,
    hovered_emitter: Option<usize>,
    stats: SimStats,
    active_preset: Option<PresetId>,
    fps: f32,
) -> UiOutput {
    let pal = Palette::for_theme(ui_state.theme);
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

    draw_chamber_border(ctx, layout, pal);
    let preset_anchor_x = draw_topbar(
        ctx,
        layout,
        sim,
        ui_state,
        active_preset,
        fps,
        pal,
        &mut actions,
    );
    draw_viewport_hud(ctx, layout, views, sim.solver_mode, pal, &mut actions);
    panels::draw_left_pane(ctx, layout, sim.solver_mode, tool, scene, pal, &mut actions);
    diag::draw_right_pane(ctx, layout, sim, views, ui_state, stats, pal, &mut actions);
    dock::draw_floating_dock(
        ctx,
        layout,
        tool.active,
        sim.solver_mode,
        ui_state,
        pal,
        &mut actions,
    );

    if ui_state.presets_open {
        presets_ui::draw_presets_popover(
            ctx,
            layout,
            preset_anchor_x,
            active_preset,
            ui_state.theme,
            pal,
            &mut actions,
        );
    }

    let pointer_over_ui = ctx.is_pointer_over_egui() || ctx.egui_wants_pointer_input();
    UiOutput {
        actions,
        pointer_over_ui,
    }
}

fn draw_chamber_border(ctx: &Context, layout: &WorkspaceLayout, pal: Palette) {
    let sim = layout.sim_viewport.to_egui();
    Area::new(Id::unique("chamber_hairline"))
        .fixed_pos(sim.min)
        .order(Order::Background)
        .interactable(false)
        .show(ctx, |ui| {
            ui.set_min_size(sim.size());
            ui.set_max_size(sim.size());
            ui.painter().rect_stroke(
                sim,
                CornerRadius::same(4),
                Stroke::new(1.0, pal.hairline_strong),
                StrokeKind::Outside,
            );
        });
}

#[allow(clippy::too_many_arguments)]
fn draw_topbar(
    ctx: &Context,
    layout: &WorkspaceLayout,
    sim: &mut SimConfig,
    ui_state: &UiState,
    active_preset: Option<PresetId>,
    fps: f32,
    pal: Palette,
    actions: &mut Vec<UiAction>,
) -> f32 {
    let rect = layout.topbar.to_egui();
    let mut preset_x = 42.0_f32;

    Area::new(Id::unique("topbar"))
        .fixed_pos(rect.min)
        .order(Order::Middle)
        .show(ctx, |ui| {
            ui.set_min_size(rect.size());
            ui.set_max_size(rect.size());

            let painter = ui.painter();
            painter.rect_filled(rect, CornerRadius::ZERO, pal.pane);
            painter.line_segment(
                [
                    pos2(rect.min.x, rect.max.y - 0.5),
                    pos2(rect.max.x, rect.max.y - 0.5),
                ],
                Stroke::new(1.0, pal.hairline),
            );

            Frame::NONE
                .inner_margin(Margin::symmetric(10, 0))
                .show(ui, |ui| {
                    ui.set_min_size(vec2(rect.width() - 20.0, rect.height()));
                    ui.horizontal_centered(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;

                        if icon_btn(
                            ui,
                            pal,
                            vec2(28.0, 28.0),
                            ui_state.left_open,
                            "Toggle tool panel ([ or M)",
                            |p, c, fg| icons::draw_pane_toggle_icon(p, c, true, fg),
                        ) {
                            actions.push(UiAction::ToggleLeftPane);
                        }

                        // Subtle vertical hairline
                        let (dr, _) = ui.allocate_exact_size(vec2(3.0, 18.0), Sense::hover());
                        ui.painter().line_segment(
                            [pos2(dr.center().x, dr.min.y), pos2(dr.center().x, dr.max.y)],
                            Stroke::new(1.0, pal.hairline_strong),
                        );

                        // Active Project / Scene selector trigger
                        preset_x = ui.cursor().min.x;
                        let scene_title =
                            active_preset.map(PresetId::title).unwrap_or("Free Chamber");
                        let scene_btn = Button::new(
                            RichText::new(format!("{scene_title}  ▾"))
                                .size(12.0)
                                .strong()
                                .color(if ui_state.presets_open {
                                    pal.accent
                                } else {
                                    pal.text
                                }),
                        )
                        .fill(if ui_state.presets_open {
                            pal.accent_soft
                        } else {
                            pal.pane_alt
                        })
                        .stroke(Stroke::new(
                            1.0,
                            if ui_state.presets_open {
                                pal.accent_stroke
                            } else {
                                pal.hairline
                            },
                        ))
                        .corner_radius(CornerRadius::same(4))
                        .min_size(vec2(128.0, 28.0));
                        if ui
                            .add(scene_btn)
                            .on_hover_text("Switch experiment / preset (P)")
                            .clicked()
                        {
                            actions.push(UiAction::TogglePresetsMenu);
                        }

                        // Physics regime pill
                        let is_comp = sim.solver_mode == SolverMode::Compressible;
                        let reg_col = if is_comp { pal.mach } else { pal.accent };
                        let reg_fill = if is_comp {
                            pal.mach_soft
                        } else {
                            pal.accent_soft
                        };
                        let reg_stroke = if is_comp {
                            pal.mach_stroke
                        } else {
                            pal.accent_stroke
                        };
                        let reg_lbl = if is_comp { "Supersonic" } else { "Low-Mach" };
                        let reg_btn = Button::new(
                            RichText::new(reg_lbl).monospace().size(11.0).color(reg_col),
                        )
                        .fill(reg_fill)
                        .stroke(Stroke::new(1.0, reg_stroke))
                        .corner_radius(CornerRadius::same(4))
                        .min_size(vec2(84.0, 28.0));
                        if ui
                            .add(reg_btn)
                            .on_hover_text("Switch solver regime: Low-Mach <-> Supersonic Euler")
                            .clicked()
                        {
                            sim.solver_mode = if is_comp {
                                SolverMode::Incompressible
                            } else {
                                SolverMode::Compressible
                            };
                        }

                        // Reset current scene button
                        if icon_btn(
                            ui,
                            pal,
                            vec2(28.0, 28.0),
                            false,
                            "Reset current scene (R)",
                            icons::draw_reset_icon,
                        ) {
                            actions.push(UiAction::ResetCurrentScene);
                        }

                        // Right-aligned controls
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;

                            if icon_btn(
                                ui,
                                pal,
                                vec2(28.0, 28.0),
                                ui_state.right_open,
                                "Toggle right Lenses & Tune pane (Tab)",
                                |p, c, fg| icons::draw_pane_toggle_icon(p, c, false, fg),
                            ) {
                                actions.push(UiAction::ToggleRightPane);
                            }

                            let tune_active =
                                ui_state.right_open && ui_state.right_tab == RightTab::Tune;
                            let tune_btn = Button::new(
                                RichText::new("Tune").size(11.5).color(if tune_active {
                                    pal.accent
                                } else {
                                    pal.muted
                                }),
                            )
                            .fill(if tune_active {
                                pal.accent_soft
                            } else {
                                Color32::TRANSPARENT
                            })
                            .stroke(Stroke::new(
                                1.0,
                                if tune_active {
                                    pal.accent_stroke
                                } else {
                                    pal.hairline
                                },
                            ))
                            .corner_radius(CornerRadius::same(4))
                            .min_size(vec2(52.0, 28.0));
                            if ui
                                .add(tune_btn)
                                .on_hover_text("Open Physics & Tune tab (T)")
                                .clicked()
                            {
                                actions.push(UiAction::ToggleTuneTab);
                            }

                            let is_light = ui_state.theme == UiTheme::Light;
                            if icon_btn(
                                ui,
                                pal,
                                vec2(28.0, 28.0),
                                false,
                                if is_light {
                                    "Switch to Dark UI"
                                } else {
                                    "Switch to Light UI"
                                },
                                |p, c, fg| icons::draw_sun_moon_icon(p, c, is_light, fg),
                            ) {
                                actions.push(UiAction::ToggleTheme);
                            }

                            // Play / Pause button (clean flat style, no loud neon block)
                            let pause_lbl = if sim.paused { "Play" } else { "Pause" };
                            let (pr, presp) =
                                ui.allocate_exact_size(vec2(66.0, 28.0), Sense::click());
                            let pfill = if sim.paused {
                                pal.accent_soft
                            } else if presp.hovered() {
                                pal.hover
                            } else {
                                pal.pane_alt
                            };
                            let pstroke = if sim.paused {
                                pal.accent_stroke
                            } else {
                                pal.hairline
                            };
                            let pfg = if sim.paused { pal.accent } else { pal.text };
                            ui.painter().rect_filled(pr, CornerRadius::same(4), pfill);
                            ui.painter().rect_stroke(
                                pr,
                                CornerRadius::same(4),
                                Stroke::new(1.0, pstroke),
                                StrokeKind::Inside,
                            );
                            icons::draw_play_pause_icon(
                                ui.painter(),
                                pos2(pr.min.x + 14.0, pr.center().y),
                                sim.paused,
                                pfg,
                            );
                            ui.painter().text(
                                pos2(pr.min.x + 26.0, pr.center().y),
                                Align2::LEFT_CENTER,
                                pause_lbl,
                                FontId::proportional(11.5),
                                pfg,
                            );
                            if presp.on_hover_text("Play / Pause (Space)").clicked() {
                                actions.push(UiAction::TogglePause);
                            }

                            if !layout.compact_topbar {
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(format!("{fps:.0} FPS"))
                                        .monospace()
                                        .size(11.0)
                                        .color(pal.faint),
                                );
                            }
                        });
                    });
                });
        });

    preset_x
}

fn draw_viewport_hud(
    ctx: &Context,
    layout: &WorkspaceLayout,
    views: &ViewLayoutState,
    solver_mode: SolverMode,
    pal: Palette,
    actions: &mut Vec<UiAction>,
) {
    let sim_rect = layout.sim_viewport.to_egui();
    let dot_col = if solver_mode == SolverMode::Compressible {
        Color32::from_rgb(245, 185, 66)
    } else {
        Color32::from_rgb(94, 234, 212)
    };

    Area::new(Id::unique("view_badge"))
        .fixed_pos(pos2(sim_rect.min.x + 10.0, sim_rect.min.y + 10.0))
        .order(Order::Middle)
        .show(ctx, |ui| {
            let resp = Frame::NONE
                .fill(pal.overlay_bg)
                .stroke(Stroke::new(1.0, pal.overlay_stroke))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let (dot_r, _) = ui.allocate_exact_size(vec2(6.0, 6.0), Sense::hover());
                        ui.painter().circle_filled(dot_r.center(), 2.8, dot_col);
                        ui.label(
                            RichText::new(views.main.badge_label_for(solver_mode))
                                .monospace()
                                .size(10.5)
                                .color(pal.overlay_text),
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
