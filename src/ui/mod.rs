mod canvas_hud;
mod color_picker;
mod colorbar;
mod diag;
mod display_tab;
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
    Align, Align2, Area, Color32, Context, CornerRadius, FontId, Frame, Id, Layout, Margin, Order,
    RichText, Sense, Stroke, StrokeKind, pos2, vec2,
};

use crate::config::{SimConfig, SolverMode, ViewLayoutState};
use crate::fluid::emitter::EmitterGpu;
use crate::fluid::fields::SimStats;
use crate::fluid::forces::SolidForceGpu;
use crate::layout::WorkspaceLayout;
use crate::project::ProjectStore;
use crate::scales::{format_live_probe, format_topbar_science};
use crate::scene::SceneObjects;
use crate::tool::ToolState;
use crate::ui::icons::Icon;
use crate::ui::state::UiState;
use crate::ui::theme::{Palette, font_semibold};
use crate::ui::widgets::icon_btn;

pub use crate::ui::state::UiAction;

pub struct UiOutput {
    pub actions: Vec<UiAction>,
    pub pointer_over_ui: bool,
    pub ui_using_pointer: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn build_ui(
    ctx: &Context,
    layout: &WorkspaceLayout,
    sim: &SimConfig,
    views: &ViewLayoutState,
    tool: &ToolState,
    scene: &SceneObjects,
    ui_state: &mut UiState,
    projects: &ProjectStore,
    can_undo: bool,
    emitter_preview: Option<EmitterGpu>,
    hovered_emitter: Option<usize>,
    selected_solid_force: Option<SolidForceGpu>,
    stats: SimStats,
    fps: f32,
    time_sec: f32,
) -> UiOutput {
    let pal = Palette::for_scheme(ui_state.color_scheme);
    let domain_m = projects.active.domain_length_m;
    let project_title = projects.active.title.clone();
    let mut telemetry_text = format_topbar_science(sim, scene, stats, domain_m);
    if sim.solver_mode == crate::config::SolverMode::Compressible {
        telemetry_text = format!("{telemetry_text}  |  τ_ac = {time_sec:.2}");
        let clamps =
            stats.euler_rho_clamps + stats.euler_pressure_clamps + stats.euler_velocity_clamps;
        if clamps > 0.5 {
            telemetry_text = format!("{telemetry_text}  |  state clamps {clamps:.0}");
        }
    }
    let probe_text = format_live_probe(stats, sim.solver_mode, domain_m);
    let mut actions = Vec::new();

    let scene_tool = tool.active.is_scene_tool();
    overlays::draw_emitter_overlays(
        ctx,
        layout,
        &scene.emitters,
        emitter_preview,
        scene.selected_emitter_idx(),
        hovered_emitter,
        scene_tool,
        ui_state.clean_view,
        time_sec,
    );
    overlays::draw_dynamic_solid_markers(
        ctx,
        layout,
        &scene.shapes,
        sim.canvas_style.is_light(),
        ui_state.clean_view,
    );
    overlays::draw_selected_solid_handle(
        ctx,
        layout,
        scene.selected_solid_idx().map(|i| scene.shapes[i]),
        scene_tool,
        sim.canvas_style.is_light(),
        ui_state.clean_view,
    );
    overlays::draw_selected_solid_forces(
        ctx,
        layout,
        scene,
        selected_solid_force,
        sim.solver_mode,
        stats,
        domain_m,
        scene_tool,
        sim.canvas_style.is_light(),
        ui_state.clean_view,
    );

    draw_chamber_border(ctx, layout, pal);
    let (preset_anchor_x, regime_anchor_x) =
        draw_topbar(ctx, layout, sim, ui_state, projects, fps, pal, &mut actions);
    canvas_hud::draw_canvas_hud(
        ctx,
        layout,
        views,
        sim.solver_mode,
        sim.canvas_style,
        &projects.active.experiment_note,
        ui_state.note_open,
        ui_state.clean_view,
        ui_state.toast_msg.as_deref(),
        stats,
        domain_m,
        pal,
        &mut actions,
    );
    dock::draw_tool_rail(
        ctx,
        layout,
        tool.active,
        sim.solver_mode,
        ui_state,
        can_undo,
        pal,
        &mut actions,
    );
    panels::draw_left_pane(
        ctx,
        layout,
        sim.solver_mode,
        domain_m,
        time_sec,
        tool,
        scene,
        stats,
        selected_solid_force,
        pal,
        &mut actions,
    );
    diag::draw_right_pane(
        ctx,
        layout,
        sim,
        views,
        scene,
        ui_state,
        stats,
        &project_title,
        projects.active.domain_length_m,
        pal,
        &mut actions,
    );
    dock::draw_status_bar(
        ctx,
        layout,
        sim.solver_mode,
        &telemetry_text,
        probe_text.as_deref(),
        ui_state.clean_view,
        pal,
    );

    if ui_state.presets_open {
        presets_ui::draw_projects_popover(
            ctx,
            layout,
            preset_anchor_x,
            projects,
            ui_state,
            pal,
            &mut actions,
        );
    } else if ui_state.regime_menu_open {
        presets_ui::draw_regime_popover(
            ctx,
            layout,
            regime_anchor_x,
            sim.solver_mode,
            pal,
            &mut actions,
        );
    }

    let pointer_over_ui = ctx.is_pointer_over_egui() || ctx.egui_wants_pointer_input();
    let ui_using_pointer = ctx.egui_is_using_pointer();
    UiOutput {
        actions,
        pointer_over_ui,
        ui_using_pointer,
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
                CornerRadius::ZERO,
                Stroke::new(1.0, pal.hairline),
                StrokeKind::Inside,
            );
        });
}

#[allow(clippy::too_many_arguments)]
fn draw_topbar_pill(
    ui: &mut egui::Ui,
    size: egui::Vec2,
    fill: Color32,
    stroke: Color32,
    fg: Color32,
    left_icon: Option<Icon>,
    label: &str,
    right_icon: Option<Icon>,
    semibold: bool,
    tooltip: &str,
) -> bool {
    let (r, resp) = ui.allocate_exact_size(size, Sense::click());
    let p = ui.painter();
    p.rect_filled(r, CornerRadius::same(3), fill);
    p.rect_stroke(
        r,
        CornerRadius::same(3),
        Stroke::new(1.0, stroke),
        StrokeKind::Inside,
    );
    let mut x_left = r.min.x + 10.0;
    if let Some(ic) = left_icon {
        icons::paint_icon(p, pos2(x_left + 7.0, r.center().y), 15.0, ic, fg);
        x_left += 21.0;
    }
    let mut x_right = r.max.x - 10.0;
    if let Some(ic) = right_icon {
        icons::paint_icon(p, pos2(x_right - 6.0, r.center().y), 13.0, ic, fg);
        x_right -= 18.0;
    }
    let font = if semibold {
        font_semibold(12.5)
    } else {
        FontId::proportional(12.5)
    };
    let clip = egui::Rect::from_min_max(
        pos2(x_left, r.min.y),
        pos2(x_right.max(x_left + 8.0), r.max.y),
    );
    p.with_clip_rect(clip).text(
        pos2(x_left, r.center().y),
        Align2::LEFT_CENTER,
        label,
        font,
        fg,
    );
    resp.on_hover_text(tooltip).clicked()
}

#[allow(clippy::too_many_arguments)]
fn draw_topbar(
    ctx: &Context,
    layout: &WorkspaceLayout,
    sim: &SimConfig,
    ui_state: &UiState,
    projects: &ProjectStore,
    fps: f32,
    pal: Palette,
    actions: &mut Vec<UiAction>,
) -> (f32, f32) {
    let rect = layout.topbar.to_egui();
    let mut preset_x = 46.0_f32;
    let mut regime_x = 200.0_f32;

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
                .inner_margin(Margin::symmetric(8, 0))
                .show(ui, |ui| {
                    ui.set_min_size(vec2(rect.width() - 16.0, rect.height()));
                    ui.horizontal_centered(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;

                        if icon_btn(
                            ui,
                            pal,
                            vec2(28.0, 28.0),
                            ui_state.left_open,
                            "Toggle inspector panel ([ or M)",
                            Icon::PanelLeft,
                        ) {
                            actions.push(UiAction::ToggleLeftPane);
                        }

                        let (dr, _) = ui.allocate_exact_size(vec2(4.0, 18.0), Sense::hover());
                        ui.painter().line_segment(
                            [pos2(dr.center().x, dr.min.y), pos2(dr.center().x, dr.max.y)],
                            Stroke::new(1.0, pal.hairline_strong),
                        );

                        // Active Project / Experiment selector
                        preset_x = ui.cursor().min.x;
                        let scene_title = projects.active.title.as_str();
                        let title_w = (scene_title.len() as f32 * 7.2 + 64.0).clamp(132.0, 210.0);
                        if draw_topbar_pill(
                            ui,
                            vec2(title_w, 28.0),
                            if ui_state.presets_open {
                                pal.accent_soft
                            } else {
                                pal.surface
                            },
                            if ui_state.presets_open {
                                pal.accent_stroke
                            } else {
                                pal.hairline
                            },
                            if ui_state.presets_open {
                                pal.accent
                            } else {
                                pal.text
                            },
                            Some(Icon::Folder),
                            scene_title,
                            Some(Icon::ChevronDown),
                            true,
                            "Projects & experiments (P)",
                        ) {
                            actions.push(UiAction::TogglePresetsMenu);
                        }

                        // Physics regime selector
                        regime_x = ui.cursor().min.x;
                        let is_comp = sim.solver_mode == SolverMode::Compressible;
                        let (reg_col, reg_fill, reg_stroke, reg_lbl) = if is_comp {
                            (pal.mach, pal.mach_soft, pal.mach_stroke, "Supersonic")
                        } else {
                            (pal.accent, pal.accent_soft, pal.accent_stroke, "Low-Mach")
                        };
                        if draw_topbar_pill(
                            ui,
                            vec2(104.0, 28.0),
                            reg_fill,
                            reg_stroke,
                            reg_col,
                            None,
                            reg_lbl,
                            Some(Icon::ChevronDown),
                            true,
                            "Project physics regime (keeps obstacles on switch)",
                        ) {
                            actions.push(UiAction::ToggleRegimeMenu);
                        }

                        if icon_btn(
                            ui,
                            pal,
                            vec2(28.0, 28.0),
                            false,
                            "Reset current project (R)",
                            Icon::RotateCcw,
                        ) {
                            actions.push(UiAction::ResetCurrentScene);
                        }

                        if !layout.compact_topbar
                            && draw_topbar_pill(
                                ui,
                                vec2(72.0, 28.0),
                                pal.surface,
                                pal.hairline,
                                pal.muted,
                                Some(Icon::Save),
                                "Save",
                                None,
                                false,
                                "Save project with custom name (Ctrl+S)",
                            )
                        {
                            actions.push(UiAction::OpenSavePrompt);
                        }

                        // Right-aligned controls
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;

                            if icon_btn(
                                ui,
                                pal,
                                vec2(28.0, 28.0),
                                ui_state.right_open,
                                "Toggle right Lenses / Physics / Display pane (Tab)",
                                Icon::PanelRight,
                            ) {
                                actions.push(UiAction::ToggleRightPane);
                            }

                            if icon_btn(
                                ui,
                                pal,
                                vec2(28.0, 28.0),
                                ui_state.clean_view,
                                if ui_state.clean_view {
                                    "Restore viewport overlays (O)"
                                } else {
                                    "Clean viewport — hide title, tips, edge markers & emitters (O)"
                                },
                                if ui_state.clean_view {
                                    Icon::EyeOff
                                } else {
                                    Icon::Eye
                                },
                            ) {
                                actions.push(UiAction::ToggleCleanView);
                            }

                            let pause_lbl = if sim.paused { "Play" } else { "Pause" };
                            let pause_ic = if sim.paused { Icon::Play } else { Icon::Pause };
                            if draw_topbar_pill(
                                ui,
                                vec2(78.0, 28.0),
                                if sim.paused {
                                    pal.accent_soft
                                } else {
                                    pal.surface
                                },
                                if sim.paused {
                                    pal.accent_stroke
                                } else {
                                    pal.hairline
                                },
                                if sim.paused { pal.accent } else { pal.text },
                                Some(pause_ic),
                                pause_lbl,
                                None,
                                true,
                                "Play / Pause (Space)",
                            ) {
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

    (preset_x, regime_x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::AppSession;
    use crate::ui::state::UiAction;

    fn run_ui_frame(
        ctx: &egui::Context,
        layout: &WorkspaceLayout,
        session: &mut AppSession,
        raw_input: egui::RawInput,
    ) -> UiOutput {
        let mut out = None;
        let mut full = ctx.run_ui(raw_input, |ui| {
            out = Some(build_ui(
                ui.ctx(),
                layout,
                &session.sim,
                &session.views,
                &session.tool,
                &session.scene,
                &mut session.ui,
                &session.projects,
                false,
                None,
                None,
                None,
                crate::fluid::fields::SimStats::default(),
                60.0,
                0.0,
            ));
        });
        full.textures_delta.clear();
        out.expect("build_ui must run")
    }

    #[test]
    fn headless_ui_builds_without_actions_and_preserves_readonly_state() {
        let ctx = egui::Context::default();
        let layout = WorkspaceLayout::compute(1240.0, 880.0);
        let mut session = AppSession::default();
        let sim_before = (session.sim.vel_grid, session.sim.bloom, session.sim.paused);
        let scene_before = (
            session.scene.shapes.len(),
            session.scene.emitters.len(),
            session.scene.boundary.ports.len(),
        );
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1240.0, 880.0),
            )),
            ..Default::default()
        };
        let out = run_ui_frame(&ctx, &layout, &mut session, raw);
        assert!(out.actions.is_empty());
        assert_eq!(
            sim_before,
            (session.sim.vel_grid, session.sim.bloom, session.sim.paused)
        );
        assert_eq!(
            scene_before,
            (
                session.scene.shapes.len(),
                session.scene.emitters.len(),
                session.scene.boundary.ports.len()
            )
        );
    }

    #[test]
    fn save_prompt_requests_focus_once_and_handles_enter_escape() {
        let ctx = egui::Context::default();
        theme::apply_theme(&ctx, state::ColorScheme::Charcoal);
        let layout = WorkspaceLayout::compute(1240.0, 880.0);
        let mut session = AppSession::default();
        session.ui.presets_open = true;
        session.ui.save_prompt_open = true;
        session.ui.save_prompt_focus_pending = true;
        session.ui.save_name_buf = "Saved Name".into();
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1240.0, 880.0));
        let base = |time: f64| egui::RawInput {
            screen_rect: Some(screen),
            time: Some(time),
            ..Default::default()
        };

        let _ = run_ui_frame(&ctx, &layout, &mut session, base(0.0));
        assert!(!session.ui.save_prompt_focus_pending);
        let focused_after_open = ctx.memory(|m| m.focused());
        assert!(
            focused_after_open.is_some(),
            "save prompt must focus the name field"
        );
        let _ = run_ui_frame(&ctx, &layout, &mut session, base(0.01));
        assert_eq!(ctx.memory(|m| m.focused()), focused_after_open);

        let mut enter = base(0.02);
        enter.events.push(egui::Event::Key {
            key: egui::Key::Enter,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let out = run_ui_frame(&ctx, &layout, &mut session, enter);
        assert!(
            out.actions
                .iter()
                .any(|a| matches!(a, UiAction::SaveProjectAs(name) if name == "Saved Name")),
            "Enter in save prompt must emit SaveProjectAs, got {:?}",
            out.actions
        );

        let mut escape = base(0.03);
        escape.events.push(egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let out = run_ui_frame(&ctx, &layout, &mut session, escape);
        assert!(
            out.actions
                .iter()
                .any(|a| matches!(a, UiAction::CloseSavePrompt)),
            "Escape in save prompt must emit CloseSavePrompt, got {:?}",
            out.actions
        );
    }

    #[test]
    fn headless_ui_click_emits_action_instead_of_mutating_domain_state() {
        let ctx = egui::Context::default();
        theme::apply_theme(&ctx, state::ColorScheme::Charcoal);
        let layout = WorkspaceLayout::compute(1240.0, 880.0);
        let mut session = AppSession::default();
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1240.0, 880.0));
        let pos = egui::pos2(22.0, 21.0);
        let base = |time: f64| egui::RawInput {
            screen_rect: Some(screen),
            time: Some(time),
            ..Default::default()
        };

        let mut moved = base(0.0);
        moved.events.push(egui::Event::PointerMoved(pos));
        let _ = run_ui_frame(&ctx, &layout, &mut session, moved);
        let mut moved2 = base(0.008);
        moved2.events.push(egui::Event::PointerMoved(pos));
        let _ = run_ui_frame(&ctx, &layout, &mut session, moved2);

        let mut pressed = base(0.016);
        pressed.events.push(egui::Event::PointerMoved(pos));
        pressed.events.push(egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        });
        let pressed_out = run_ui_frame(&ctx, &layout, &mut session, pressed);
        assert!(
            pressed_out.ui_using_pointer,
            "pointer press on a UI widget must report active gesture"
        );

        let mut held = base(0.032);
        held.events.push(egui::Event::PointerMoved(pos));
        let held_out = run_ui_frame(&ctx, &layout, &mut session, held);
        assert!(
            held_out.ui_using_pointer,
            "held pointer gesture must stay active across frames"
        );

        let mut released = base(0.048);
        released.events.push(egui::Event::PointerMoved(pos));
        released.events.push(egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        });
        let out = run_ui_frame(&ctx, &layout, &mut session, released);
        assert!(
            !out.ui_using_pointer,
            "pointer release must end the UI gesture so the edit commits once"
        );
        assert!(
            out.actions
                .iter()
                .any(|a| matches!(a, UiAction::ToggleLeftPane)),
            "expected ToggleLeftPane action from clicked topbar button, got {:?}",
            out.actions
        );
        assert!(
            session.ui.left_open,
            "UI must not mutate UiState directly for action-backed controls"
        );
    }
}
