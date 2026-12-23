use egui::{
    Align, Area, Button, Color32, Context, CornerRadius, Frame, Id, Layout, Margin, Order,
    RichText, ScrollArea, Sense, Shadow, Stroke, StrokeKind, pos2, vec2,
};

use crate::config::SolverMode;
use crate::layout::WorkspaceLayout;
use crate::presets::PresetId;
use crate::project::ProjectStore;
use crate::ui::icons;
use crate::ui::state::{UiAction, UiTheme};
use crate::ui::theme::Palette;
use crate::ui::widgets::icon_btn;

fn popover_shadow(theme: UiTheme) -> Shadow {
    match theme {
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
    }
}

/// Modeless Projects popover unifying built-in experiments and saved `.gaslab` recipes.
pub fn draw_projects_popover(
    ctx: &Context,
    layout: &WorkspaceLayout,
    anchor_x: f32,
    projects: &ProjectStore,
    theme: UiTheme,
    pal: Palette,
    actions: &mut Vec<UiAction>,
) {
    let pop_w = 328.0_f32.min(layout.screen_pt[0] - 24.0);
    let x = anchor_x.clamp(8.0, (layout.screen_pt[0] - pop_w - 8.0).max(8.0));
    let y = layout.topbar.bottom() + 4.0;
    let max_h = (layout.screen_pt[1] - y - 24.0).max(220.0);

    Area::new(Id::unique("projects_popover"))
        .fixed_pos(pos2(x, y))
        .order(Order::Foreground)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(pal.pane)
                .stroke(Stroke::new(1.0, pal.hairline_strong))
                .corner_radius(CornerRadius::same(8))
                .shadow(popover_shadow(theme))
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    let inner_w = pop_w - 20.0;
                    ui.set_min_width(inner_w);
                    ui.set_max_width(inner_w);
                    ui.set_max_height(max_h);

                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Projects & Experiments · P")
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
                    // Quick project actions row: New Low-Mach | New Supersonic | Save Current
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let w3 = (inner_w - 8.0) / 3.0;
                        let mk = |lbl: &str, fg: Color32, fill: Color32| {
                            Button::new(RichText::new(lbl).size(10.5).color(fg))
                                .fill(fill)
                                .stroke(Stroke::new(1.0, pal.hairline))
                                .corner_radius(CornerRadius::same(4))
                                .min_size(vec2(w3, 24.0))
                        };
                        if ui
                            .add(mk("+ Low-Mach", pal.text, pal.pane_alt))
                            .on_hover_text("Start a blank Low-Mach chamber")
                            .clicked()
                        {
                            actions.push(UiAction::NewBlankProject(SolverMode::Incompressible));
                        }
                        if ui
                            .add(mk("+ Supersonic", pal.mach, pal.mach_soft))
                            .on_hover_text("Start a blank Supersonic Euler chamber")
                            .clicked()
                        {
                            actions.push(UiAction::NewBlankProject(SolverMode::Compressible));
                        }
                        if ui
                            .add(mk("Save .gaslab", pal.accent, pal.accent_soft))
                            .on_hover_text("Save current scene recipe to projects/")
                            .clicked()
                        {
                            actions.push(UiAction::SaveCurrentProject);
                        }
                    });

                    ui.add_space(5.0);
                    let (div, _) = ui.allocate_exact_size(vec2(inner_w, 1.0), Sense::hover());
                    ui.painter()
                        .rect_filled(div, CornerRadius::ZERO, pal.hairline);
                    ui.add_space(4.0);

                    ScrollArea::vertical().show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 3.0;

                        if !projects.saved.is_empty() {
                            ui.label(
                                RichText::new("SAVED PROJECTS")
                                    .monospace()
                                    .size(9.5)
                                    .color(pal.faint),
                            );
                            for (idx, entry) in projects.saved.iter().enumerate() {
                                let is_active = projects.active_saved_idx == Some(idx);
                                let is_sup = entry.recipe.solver_mode == SolverMode::Compressible;
                                match draw_project_row(
                                    ui,
                                    inner_w,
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
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new("BUILT-IN EXPERIMENTS")
                                    .monospace()
                                    .size(9.5)
                                    .color(pal.faint),
                            );
                        }

                        for id in PresetId::ALL {
                            let is_active = projects.active_preset == Some(id);
                            if matches!(
                                draw_project_row(
                                    ui,
                                    inner_w,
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
    let mut del_clicked = false;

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
                        RichText::new(title)
                            .size(12.0)
                            .strong()
                            .color(if is_active { active_col } else { pal.text }),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if deletable
                            && icon_btn(
                                ui,
                                pal,
                                vec2(18.0, 18.0),
                                false,
                                "Delete saved project",
                                icons::draw_close_icon,
                            )
                        {
                            del_clicked = true;
                        }
                        let tag = if is_sup { "SUPERSONIC" } else { "LOW-MACH" };
                        let tag_col = if is_sup { pal.mach } else { pal.faint };
                        ui.label(RichText::new(tag).monospace().size(9.0).color(tag_col));
                    });
                });
                ui.label(RichText::new(subtitle).size(10.5).color(pal.muted));
            });
        })
        .response
        .interact(Sense::click());
    if resp.hovered() && !is_active {
        ui.painter().rect_stroke(
            resp.rect,
            CornerRadius::same(5),
            Stroke::new(1.0, pal.hairline_strong),
            StrokeKind::Inside,
        );
    }
    if del_clicked {
        Some(RowClick::Delete)
    } else if resp.clicked() {
        Some(RowClick::Select)
    } else {
        None
    }
}

/// Modeless Regime popover explaining solver regimes and preserving geometry on switch.
pub fn draw_regime_popover(
    ctx: &Context,
    layout: &WorkspaceLayout,
    anchor_x: f32,
    current_mode: SolverMode,
    theme: UiTheme,
    pal: Palette,
    actions: &mut Vec<UiAction>,
) {
    let pop_w = 296.0_f32.min(layout.screen_pt[0] - 24.0);
    let x = anchor_x.clamp(8.0, (layout.screen_pt[0] - pop_w - 8.0).max(8.0));
    let y = layout.topbar.bottom() + 4.0;

    Area::new(Id::unique("regime_popover"))
        .fixed_pos(pos2(x, y))
        .order(Order::Foreground)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(pal.pane)
                .stroke(Stroke::new(1.0, pal.hairline_strong))
                .corner_radius(CornerRadius::same(8))
                .shadow(popover_shadow(theme))
                .inner_margin(Margin::same(12))
                .show(ui, |ui| {
                    let inner_w = pop_w - 24.0;
                    ui.set_min_width(inner_w);
                    ui.set_max_width(inner_w);

                    ui.label(
                        RichText::new("Physics Regime")
                            .size(12.5)
                            .strong()
                            .color(pal.text),
                    );
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(
                            "Each project binds a solver regime. Switching keeps all obstacles, boundaries, and emitters while re-initializing flow.",
                        )
                        .size(11.0)
                        .color(pal.muted),
                    );
                    ui.add_space(8.0);

                    let w2 = (inner_w - 6.0) * 0.5;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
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
                            let resp = Frame::NONE
                                .fill(if active { fill } else { pal.pane_alt })
                                .stroke(Stroke::new(
                                    1.0,
                                    if active { stroke } else { pal.hairline },
                                ))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::same(8))
                                .show(ui, |ui| {
                                    ui.set_min_width(w2 - 16.0);
                                    ui.set_max_width(w2 - 16.0);
                                    ui.vertical(|ui| {
                                        ui.label(
                                            RichText::new(title)
                                                .size(12.0)
                                                .strong()
                                                .color(if active { fg } else { pal.text }),
                                        );
                                        ui.label(RichText::new(desc).size(10.0).color(pal.muted));
                                    });
                                })
                                .response
                                .interact(Sense::click());
                            if resp.clicked() {
                                actions.push(UiAction::SetSolverMode(mode));
                            }
                        }
                    });
                });
        });
}
