use egui::{
    Align2, Area, Color32, Context, CornerRadius, FontId, Frame, Id, Margin, Order, Rect,
    ScrollArea, Sense, Stroke, StrokeKind, pos2, vec2,
};

use crate::config::{SimConfig, SolverMode, ViewKind, ViewLayoutState};
use crate::fluid::fields::SimStats;
use crate::layout::WorkspaceLayout;
use crate::scales::{comp_pressure_kpa, comp_temp_k, low_mach_dp_pa, low_mach_temp_c};
use crate::scene::SceneObjects;
use crate::ui::display_tab;
use crate::ui::state::{RightTab, UiAction, UiState};
use crate::ui::theme::{Palette, font_semibold};
use crate::ui::tune;

// Diagnostic cards report measured field extrema; `render::norm` floors only define
// the color-mapping scale shared by the shader and the colorbar.
fn format_metric(
    view: ViewKind,
    mode: SolverMode,
    stats: SimStats,
    domain_m: f32,
) -> (&'static str, String) {
    match (mode, view) {
        (SolverMode::Compressible, ViewKind::Velocity) => {
            ("max", format!("{:.2} Ma", stats.max_speed))
        }
        (SolverMode::Compressible, ViewKind::Pressure) => {
            let p_lo = comp_pressure_kpa(stats.pressure_min);
            let p_hi = comp_pressure_kpa(stats.pressure_max);
            ("p", format!("{p_lo:.0}…{p_hi:.0} kPa"))
        }
        (SolverMode::Compressible, ViewKind::Vorticity) => {
            ("|∇ρ|", format!("{:.0} (sim)", stats.max_vort))
        }
        (SolverMode::Compressible, ViewKind::Temperature) => {
            let t_lo = comp_temp_k(stats.min_temp);
            let t_hi = comp_temp_k(stats.max_temp);
            ("T", format!("{t_lo:.0}…{t_hi:.0} K"))
        }
        (_, ViewKind::Tracer) => ("smoke", format!("{:.2} (sim)", stats.max_smoke)),
        (_, ViewKind::Velocity) => ("max", format!("{:.2} m/s", stats.max_speed * domain_m)),
        (_, ViewKind::Pressure) => {
            let p_lo = low_mach_dp_pa(stats.pressure_min, domain_m);
            let p_hi = low_mach_dp_pa(stats.pressure_max, domain_m);
            ("Δp", format!("{p_lo:+.2}…{p_hi:+.2} Pa"))
        }
        (_, ViewKind::Vorticity) => ("peak", format!("{:.0} s⁻¹", stats.max_vort)),
        (_, ViewKind::Temperature) => {
            let t_lo = low_mach_temp_c(stats.min_temp);
            let t_hi = low_mach_temp_c(stats.max_temp);
            ("T", format!("{t_lo:.0}…{t_hi:.0} °C"))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_right_pane(
    ctx: &Context,
    layout: &WorkspaceLayout,
    sim: &SimConfig,
    views: &ViewLayoutState,
    scene: &SceneObjects,
    ui_state: &UiState,
    stats: SimStats,
    project_title: &str,
    domain_m: f32,
    pal: Palette,
    actions: &mut Vec<UiAction>,
) {
    let Some(pane) = layout.right_pane else {
        return;
    };
    let pane_rect = pane.to_egui();
    let tab_h = layout.right_tab_h;

    Area::new(Id::unique("right_split_pane"))
        .fixed_pos(pane_rect.min)
        .order(Order::Middle)
        .show(ctx, |ui| {
            ui.set_min_size(pane_rect.size());
            ui.set_max_size(pane_rect.size());

            {
                let painter = ui.painter();
                match ui_state.right_tab {
                    RightTab::Lenses => paint_lenses_backdrop(painter, pane_rect, layout, pal),
                    RightTab::Physics | RightTab::Display => {
                        painter.rect_filled(pane_rect, CornerRadius::ZERO, pal.pane);
                    }
                }
                painter.line_segment(
                    [
                        pos2(pane_rect.min.x + 0.5, pane_rect.min.y),
                        pos2(pane_rect.min.x + 0.5, pane_rect.max.y),
                    ],
                    Stroke::new(1.0, pal.hairline),
                );
            }

            // Top 3-tab header: Lenses | Physics (Project) | Display (Global)
            let tab_bar = Rect::from_min_size(
                pos2(pane_rect.min.x + 1.0, pane_rect.min.y),
                vec2(pane_rect.width() - 1.0, tab_h),
            );
            let tab_w = tab_bar.width() / 3.0;
            let tabs = [
                ("Lenses", RightTab::Lenses),
                ("Physics", RightTab::Physics),
                ("Display", RightTab::Display),
            ];
            for (idx, (label, tab_kind)) in tabs.into_iter().enumerate() {
                let x0 = tab_bar.min.x + idx as f32 * tab_w;
                let trect = Rect::from_min_size(pos2(x0, tab_bar.min.y), vec2(tab_w, tab_h));
                let active = ui_state.right_tab == tab_kind;
                let resp = ui.interact(trect, Id::unique(("right_tab", idx)), Sense::click());
                let fill = if active {
                    pal.pane
                } else if resp.hovered() {
                    pal.hover
                } else {
                    pal.surface
                };
                let painter = ui.painter();
                painter.rect_filled(trect, CornerRadius::ZERO, fill);
                painter.text(
                    trect.center(),
                    Align2::CENTER_CENTER,
                    label,
                    if active {
                        font_semibold(12.5)
                    } else {
                        FontId::proportional(12.5)
                    },
                    if active { pal.text } else { pal.muted },
                );
                if active {
                    painter.line_segment(
                        [
                            pos2(trect.min.x, trect.max.y - 1.0),
                            pos2(trect.max.x, trect.max.y - 1.0),
                        ],
                        Stroke::new(2.0, pal.accent),
                    );
                }
                if idx > 0 {
                    painter.line_segment(
                        [pos2(x0, tab_bar.min.y), pos2(x0, tab_bar.max.y)],
                        Stroke::new(1.0, pal.hairline),
                    );
                }
                if resp.clicked() {
                    actions.push(UiAction::SetRightTab(tab_kind));
                }
            }
            ui.painter().line_segment(
                [
                    pos2(tab_bar.min.x, tab_bar.max.y - 0.5),
                    pos2(tab_bar.max.x, tab_bar.max.y - 0.5),
                ],
                Stroke::new(1.0, pal.hairline),
            );

            let body = Rect::from_min_max(
                pos2(pane_rect.min.x + 1.0, pane_rect.min.y + tab_h),
                pane_rect.max,
            );
            match ui_state.right_tab {
                RightTab::Lenses => {
                    draw_lenses_overlays(
                        ui,
                        layout,
                        views,
                        sim.solver_mode,
                        stats,
                        domain_m,
                        pal,
                        actions,
                    );
                }
                RightTab::Physics => {
                    ui.scope_builder(egui::UiBuilder::new().max_rect(body), |ui| {
                        Frame::NONE
                            .inner_margin(Margin {
                                left: 12,
                                right: 6,
                                top: 10,
                                bottom: 10,
                            })
                            .show(ui, |ui| {
                                ScrollArea::vertical()
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        tune::draw_physics_contents(
                                            ui,
                                            pal,
                                            sim,
                                            scene,
                                            stats,
                                            project_title,
                                            domain_m,
                                            actions,
                                        );
                                    });
                            });
                    });
                }
                RightTab::Display => {
                    ui.scope_builder(egui::UiBuilder::new().max_rect(body), |ui| {
                        Frame::NONE
                            .inner_margin(Margin {
                                left: 12,
                                right: 6,
                                top: 10,
                                bottom: 10,
                            })
                            .show(ui, |ui| {
                                ScrollArea::vertical()
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        display_tab::draw_display_contents(
                                            ui, pal, sim, ui_state, actions,
                                        );
                                    });
                            });
                    });
                }
            }
        });
}

fn paint_lenses_backdrop(
    painter: &egui::Painter,
    pane_rect: Rect,
    layout: &WorkspaceLayout,
    pal: Palette,
) {
    let (Some(first), Some(last)) = (layout.diag_cards[0], layout.diag_cards[3]) else {
        painter.rect_filled(pane_rect, CornerRadius::ZERO, pal.pane);
        return;
    };
    let top_strip = Rect::from_min_max(pane_rect.min, pos2(pane_rect.max.x, first.y));
    let bot_strip = Rect::from_min_max(pos2(pane_rect.min.x, last.bottom()), pane_rect.max);
    let left_strip =
        Rect::from_min_max(pos2(pane_rect.min.x, first.y), pos2(first.x, last.bottom()));
    let right_strip = Rect::from_min_max(
        pos2(first.right(), first.y),
        pos2(pane_rect.max.x, last.bottom()),
    );
    for r in [top_strip, bot_strip, left_strip, right_strip] {
        painter.rect_filled(r, CornerRadius::ZERO, pal.pane);
    }
    for pair in layout.diag_cards.windows(2) {
        if let [Some(a), Some(b)] = pair {
            let gap = Rect::from_min_max(pos2(a.x, a.bottom()), pos2(a.right(), b.y));
            painter.rect_filled(gap, CornerRadius::ZERO, pal.pane);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_lenses_overlays(
    ui: &mut egui::Ui,
    layout: &WorkspaceLayout,
    views: &ViewLayoutState,
    solver_mode: SolverMode,
    stats: SimStats,
    domain_m: f32,
    pal: Palette,
    actions: &mut Vec<UiAction>,
) {
    for (slot_idx, card_opt) in layout.diag_cards.iter().enumerate() {
        let Some(card) = card_opt else { continue };
        let card_rect = card.to_egui();
        let resp = ui.interact(
            card_rect,
            Id::unique(("diag_card", slot_idx)),
            Sense::click(),
        );
        if resp.clicked() {
            actions.push(UiAction::SwapDiagSlot(slot_idx));
        }

        let view = views.diag_slots[slot_idx];
        let painter = ui.painter();

        let top_bar = Rect::from_min_size(card_rect.min, vec2(card_rect.width(), 24.0));
        let bot_bar =
            Rect::from_min_max(pos2(card_rect.min.x, card_rect.max.y - 24.0), card_rect.max);
        painter.rect_filled(
            top_bar,
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied_const(8, 10, 14, 160),
        );
        painter.rect_filled(
            bot_bar,
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied_const(8, 10, 14, 184),
        );

        painter.text(
            pos2(card_rect.min.x + 8.0, card_rect.min.y + 12.0),
            Align2::LEFT_CENTER,
            view.card_name_for(solver_mode),
            font_semibold(12.0),
            Color32::from_rgb(244, 245, 248),
        );

        let (metric_k, metric_v) = format_metric(view, solver_mode, stats, domain_m);
        painter.text(
            pos2(card_rect.min.x + 8.0, card_rect.max.y - 12.0),
            Align2::LEFT_CENTER,
            metric_k,
            FontId::monospace(10.5),
            Color32::from_rgb(180, 188, 198),
        );
        painter.text(
            pos2(card_rect.max.x - 8.0, card_rect.max.y - 12.0),
            Align2::RIGHT_CENTER,
            metric_v,
            FontId::monospace(11.0),
            Color32::from_rgb(244, 245, 248),
        );

        let border_w = if resp.hovered() { 2.0 } else { 1.0 };
        let border_col = if resp.hovered() {
            pal.accent
        } else {
            pal.hairline_strong
        };
        painter.rect_stroke(
            card_rect,
            CornerRadius::ZERO,
            Stroke::new(border_w, border_col),
            StrokeKind::Inside,
        );
        resp.on_hover_text("Click to swap with main viewport");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pressure_card_shows_signed_pressure_range_instead_of_mirrored_peak() {
        let stats = SimStats {
            max_pressure: 0.20,
            pressure_min: -0.10,
            pressure_max: 0.20,
            ..Default::default()
        };
        let (key, value) = format_metric(ViewKind::Pressure, SolverMode::Compressible, stats, 1.0);
        let expected = format!(
            "{:.0}…{:.0} kPa",
            comp_pressure_kpa(-0.10),
            comp_pressure_kpa(0.20)
        );
        assert_eq!(key, "p");
        assert_eq!(value, expected);
        assert_ne!(
            value,
            format!("peak {:.0} kPa", comp_pressure_kpa(stats.max_pressure))
        );

        let low = SimStats {
            pressure_min: -2.0,
            pressure_max: 1.0,
            ..Default::default()
        };
        let (key, value) = format_metric(ViewKind::Pressure, SolverMode::Incompressible, low, 1.0);
        assert_eq!(key, "Δp");
        assert!(value.contains(&format!("{:+.2}", low_mach_dp_pa(-2.0, 1.0))));
        assert!(value.contains(&format!("{:+.2}", low_mach_dp_pa(1.0, 1.0))));
    }

    #[test]
    fn dimensionless_cards_are_annotated_sim() {
        let stats = SimStats {
            max_vort: 12.0,
            max_smoke: 0.42,
            ..Default::default()
        };
        let (_, rho_grad) =
            format_metric(ViewKind::Vorticity, SolverMode::Compressible, stats, 1.0);
        assert_eq!(rho_grad, "12 (sim)");
        let (_, smoke) = format_metric(ViewKind::Tracer, SolverMode::Incompressible, stats, 1.0);
        assert_eq!(smoke, "0.42 (sim)");
    }
}
