use egui::{
    Align, Align2, Area, Color32, Context, CornerRadius, FontId, Frame, Id, Key, Layout, Margin,
    Order, Rect, RichText, ScrollArea, Sense, Stroke, StrokeKind, TextEdit, pos2, vec2,
};

use crate::config::SolverMode;
use crate::layout::WorkspaceLayout;
use crate::presets::PresetId;
use crate::project::ProjectStore;
use crate::ui::icons::{self, Icon};
use crate::ui::state::{UiAction, UiState};
use crate::ui::theme::{Palette, font_semibold};
use crate::ui::widgets::{action_btn, icon_btn};

/// Modeless Projects popover unifying built-in experiments and saved `.gaslab` recipes.
#[allow(clippy::too_many_arguments)]
pub fn draw_projects_popover(
    ctx: &Context,
    layout: &WorkspaceLayout,
    anchor_x: f32,
    projects: &ProjectStore,
    ui_state: &mut UiState,
    pal: Palette,
    actions: &mut Vec<UiAction>,
) {
    let pop_w = 364.0_f32.min(layout.screen_pt[0] - 24.0);
    let x = anchor_x.clamp(8.0, (layout.screen_pt[0] - pop_w - 8.0).max(8.0));
    let y = layout.topbar.bottom() + 6.0;
    let max_h = (layout.screen_pt[1] - y - 24.0).max(240.0);

    Area::new(Id::unique("projects_popover"))
        .fixed_pos(pos2(x, y))
        .order(Order::Foreground)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(pal.pane)
                .stroke(Stroke::new(1.0, pal.hairline_strong))
                .corner_radius(CornerRadius::same(10))
                .shadow(Palette::floating_shadow())
                .inner_margin(Margin::same(12))
                .show(ui, |ui| {
                    let inner_w = pop_w - 24.0;
                    ui.set_min_width(inner_w);
                    ui.set_max_width(inner_w);
                    ui.set_max_height(max_h);

                    // Clean header without cryptic shortcut letter suffix
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Projects")
                                .font(font_semibold(14.0))
                                .color(pal.text),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if icon_btn(
                                ui,
                                pal,
                                vec2(26.0, 26.0),
                                false,
                                "Close (Esc)",
                                Icon::Close,
                            ) {
                                actions.push(UiAction::ClosePopovers);
                            }
                        });
                    });

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let w3 = (inner_w - 12.0) / 3.0;
                        if action_btn(ui, pal, Some(Icon::Plus), "Low-Mach", vec2(w3, 30.0), false)
                        {
                            actions.push(UiAction::NewBlankProject(SolverMode::Incompressible));
                        }
                        if action_btn(
                            ui,
                            pal,
                            Some(Icon::Plus),
                            "Supersonic",
                            vec2(w3, 30.0),
                            false,
                        ) {
                            actions.push(UiAction::NewBlankProject(SolverMode::Compressible));
                        }
                        if action_btn(ui, pal, Some(Icon::Save), "Save as…", vec2(w3, 30.0), false)
                        {
                            actions.push(UiAction::OpenSavePrompt);
                        }
                    });

                    // Inline custom-name save bar
                    if ui_state.save_prompt_open {
                        ui.add_space(6.0);
                        Frame::NONE
                            .fill(pal.surface)
                            .stroke(Stroke::new(1.0, pal.accent_stroke))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::symmetric(8, 7))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    let edit_w = (inner_w - 84.0).max(120.0);
                                    let resp = ui.add(
                                        TextEdit::singleline(&mut ui_state.save_name_buf)
                                            .desired_width(edit_w)
                                            .hint_text("Project name…")
                                            .font(FontId::proportional(12.5)),
                                    );
                                    if ui_state.save_prompt_focus_pending {
                                        resp.request_focus();
                                        ui_state.save_prompt_focus_pending = false;
                                    }
                                    let escape = ui.input(|i| i.key_pressed(Key::Escape));
                                    let enter = ui.input(|i| i.key_pressed(Key::Enter));
                                    if escape {
                                        actions.push(UiAction::CloseSavePrompt);
                                    } else if enter
                                        || icon_btn(
                                            ui,
                                            pal,
                                            vec2(26.0, 26.0),
                                            true,
                                            "Confirm save (Enter)",
                                            Icon::Check,
                                        )
                                    {
                                        actions.push(UiAction::SaveProjectAs(
                                            ui_state.save_name_buf.clone(),
                                        ));
                                    }
                                    if icon_btn(
                                        ui,
                                        pal,
                                        vec2(26.0, 26.0),
                                        false,
                                        "Cancel",
                                        Icon::Close,
                                    ) {
                                        actions.push(UiAction::CloseSavePrompt);
                                    }
                                });
                            });
                    }

                    ui.add_space(6.0);
                    let (div, _) = ui.allocate_exact_size(vec2(inner_w, 1.0), Sense::hover());
                    ui.painter()
                        .rect_filled(div, CornerRadius::ZERO, pal.hairline);
                    ui.add_space(6.0);

                    ScrollArea::vertical().show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 4.0;
                        let row_w = ui.available_width();

                        if !projects.load_errors.is_empty() {
                            ui.label(
                                RichText::new("UNREADABLE PROJECT FILES")
                                    .font(font_semibold(11.0))
                                    .color(pal.danger),
                            );
                            for err in &projects.load_errors {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new(&err.file_name)
                                            .monospace()
                                            .size(11.0)
                                            .color(pal.text),
                                    );
                                    ui.label(
                                        RichText::new(&err.reason).size(10.5).color(pal.muted),
                                    );
                                });
                            }
                            ui.add_space(6.0);
                        }

                        if !projects.saved.is_empty() {
                            ui.label(
                                RichText::new("SAVED PROJECTS")
                                    .font(font_semibold(11.0))
                                    .color(pal.faint),
                            );
                            for (idx, entry) in projects.saved.iter().enumerate() {
                                let is_active = projects.active_saved_idx == Some(idx);
                                let is_sup = entry.recipe.solver_mode == SolverMode::Compressible;
                                match draw_project_row(
                                    ui,
                                    row_w,
                                    &entry.recipe.title,
                                    &entry.recipe.subtitle,
                                    is_active,
                                    is_sup,
                                    true,
                                    pal,
                                ) {
                                    Some(RowClick::Select) => {
                                        actions.push(UiAction::LoadSavedProject(idx));
                                    }
                                    Some(RowClick::Delete) => {
                                        actions.push(UiAction::DeleteSavedProject(idx));
                                    }
                                    None => {}
                                }
                            }
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new("BUILT-IN EXPERIMENTS")
                                    .font(font_semibold(11.0))
                                    .color(pal.faint),
                            );
                        }

                        for id in PresetId::ALL {
                            let is_active = projects.active_preset == Some(id);
                            if matches!(
                                draw_project_row(
                                    ui,
                                    row_w,
                                    id.title(),
                                    id.subtitle(),
                                    is_active,
                                    id.is_supersonic(),
                                    false,
                                    pal,
                                ),
                                Some(RowClick::Select)
                            ) {
                                actions.push(UiAction::LoadPreset(id));
                            }
                        }
                    });
                });
        });
}

#[derive(Clone, Copy)]
enum RowClick {
    Select,
    Delete,
}

/// Non-overlapping split row: left area loads project, right delete button is strictly disjoint.
#[allow(clippy::too_many_arguments)]
fn draw_project_row(
    ui: &mut egui::Ui,
    inner_w: f32,
    title: &str,
    subtitle: &str,
    is_active: bool,
    is_sup: bool,
    deletable: bool,
    pal: Palette,
) -> Option<RowClick> {
    let active_fill = if is_sup {
        pal.mach_soft
    } else {
        pal.accent_soft
    };
    let active_col = if is_sup { pal.mach } else { pal.accent };
    let active_stroke = if is_sup {
        pal.mach_stroke
    } else {
        pal.accent_stroke
    };

    let row_h = 52.0;
    let del_w = if deletable { 34.0 } else { 0.0 };
    let main_w = (inner_w - del_w).max(120.0);

    let mut result = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let (main_r, main_resp) = ui.allocate_exact_size(vec2(main_w, row_h), Sense::click());
        let p = ui.painter();
        let bg = if is_active {
            active_fill
        } else if main_resp.hovered() {
            pal.hover
        } else {
            pal.surface
        };
        let border = if is_active {
            active_stroke
        } else if main_resp.hovered() {
            pal.hairline_strong
        } else {
            pal.hairline
        };
        p.rect_filled(main_r, CornerRadius::same(8), bg);
        p.rect_stroke(
            main_r,
            CornerRadius::same(8),
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );

        let tag = if is_sup { "SUPERSONIC" } else { "LOW-MACH" };
        let tag_col = if is_sup { pal.mach } else { pal.faint };
        p.text(
            pos2(main_r.max.x - 10.0, main_r.min.y + 16.0),
            Align2::RIGHT_CENTER,
            tag,
            FontId::monospace(10.0),
            tag_col,
        );

        let clip = Rect::from_min_max(
            pos2(main_r.min.x + 10.0, main_r.min.y + 4.0),
            pos2(main_r.max.x - 84.0, main_r.min.y + 28.0),
        );
        p.with_clip_rect(clip).text(
            pos2(main_r.min.x + 10.0, main_r.min.y + 16.0),
            Align2::LEFT_CENTER,
            title,
            font_semibold(13.0),
            if is_active { active_col } else { pal.text },
        );

        let sub_clip = Rect::from_min_max(
            pos2(main_r.min.x + 10.0, main_r.min.y + 26.0),
            pos2(main_r.max.x - 10.0, main_r.max.y - 4.0),
        );
        p.with_clip_rect(sub_clip).text(
            pos2(main_r.min.x + 10.0, main_r.min.y + 36.0),
            Align2::LEFT_CENTER,
            subtitle,
            FontId::proportional(11.5),
            pal.muted,
        );

        if main_resp.clicked() {
            result = Some(RowClick::Select);
        }

        if deletable {
            let (del_r, del_resp) = ui.allocate_exact_size(vec2(30.0, row_h), Sense::click());
            let p = ui.painter();
            let dfill = if del_resp.hovered() {
                pal.danger_soft
            } else {
                pal.surface
            };
            let dstroke = if del_resp.hovered() {
                Color32::from_rgba_unmultiplied(pal.danger.r(), pal.danger.g(), pal.danger.b(), 120)
            } else {
                pal.hairline
            };
            p.rect_filled(del_r, CornerRadius::same(8), dfill);
            p.rect_stroke(
                del_r,
                CornerRadius::same(8),
                Stroke::new(1.0, dstroke),
                StrokeKind::Inside,
            );
            icons::paint_icon(
                p,
                del_r.center(),
                15.0,
                Icon::Trash,
                if del_resp.hovered() {
                    pal.danger
                } else {
                    pal.muted
                },
            );
            if del_resp.on_hover_text("Delete saved project").clicked() {
                result = Some(RowClick::Delete);
            }
        }
    });
    result
}

/// Modeless Regime popover explaining solver regimes and preserving geometry on switch.
pub fn draw_regime_popover(
    ctx: &Context,
    layout: &WorkspaceLayout,
    anchor_x: f32,
    current_mode: SolverMode,
    pal: Palette,
    actions: &mut Vec<UiAction>,
) {
    let pop_w = 324.0_f32.min(layout.screen_pt[0] - 24.0);
    let x = anchor_x.clamp(8.0, (layout.screen_pt[0] - pop_w - 8.0).max(8.0));
    let y = layout.topbar.bottom() + 6.0;

    Area::new(Id::unique("regime_popover"))
        .fixed_pos(pos2(x, y))
        .order(Order::Foreground)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(pal.pane)
                .stroke(Stroke::new(1.0, pal.hairline_strong))
                .corner_radius(CornerRadius::same(10))
                .shadow(Palette::floating_shadow())
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    let inner_w = pop_w - 28.0;
                    ui.set_min_width(inner_w);
                    ui.set_max_width(inner_w);

                    ui.label(
                        RichText::new("Physics Regime")
                            .font(font_semibold(14.0))
                            .color(pal.text),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "Switching regimes keeps all obstacles, boundaries, and emitters while re-initializing the flow field.",
                        )
                        .size(12.0)
                        .color(pal.muted),
                    );
                    ui.add_space(10.0);

                    let w2 = (inner_w - 8.0) * 0.5;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let opts = [
                            (
                                SolverMode::Incompressible,
                                "Low-Mach",
                                "Smoke · Buoyancy\nCombustion · Vortices",
                                pal.accent,
                                pal.accent_soft,
                                pal.accent_stroke,
                            ),
                            (
                                SolverMode::Compressible,
                                "Supersonic",
                                "Euler Shocks · Mach\nSchlieren · Nozzles",
                                pal.mach,
                                pal.mach_soft,
                                pal.mach_stroke,
                            ),
                        ];
                        for (mode, title, desc, fg, fill, stroke) in opts {
                            let active = current_mode == mode;
                            let (r, resp) =
                                ui.allocate_exact_size(vec2(w2, 74.0), Sense::click());
                            let p = ui.painter();
                            let bg = if active {
                                fill
                            } else if resp.hovered() {
                                pal.hover
                            } else {
                                pal.surface
                            };
                            let brd = if active {
                                stroke
                            } else if resp.hovered() {
                                pal.hairline_strong
                            } else {
                                pal.hairline
                            };
                            p.rect_filled(r, CornerRadius::same(8), bg);
                            p.rect_stroke(
                                r,
                                CornerRadius::same(8),
                                Stroke::new(1.0, brd),
                                StrokeKind::Inside,
                            );
                            p.text(
                                pos2(r.min.x + 10.0, r.min.y + 18.0),
                                Align2::LEFT_CENTER,
                                title,
                                font_semibold(13.0),
                                if active { fg } else { pal.text },
                            );
                            p.text(
                                pos2(r.min.x + 10.0, r.min.y + 46.0),
                                Align2::LEFT_CENTER,
                                desc,
                                FontId::proportional(11.5),
                                pal.muted,
                            );
                            if resp.clicked() {
                                actions.push(UiAction::SetSolverMode(mode));
                            }
                        }
                    });
                });
        });
}
