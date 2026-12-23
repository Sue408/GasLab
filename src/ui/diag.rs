use crate::config::{SolverMode, ViewKind, ViewLayoutState};
use crate::fluid::fields::SimStats;
use crate::layout::WorkspaceLayout;
use crate::ui::{UiAction, theme};
use egui::{
    Align2, Area, Color32, Context, CornerRadius, FontId, Id, Order, Sense, Stroke, StrokeKind,
    pos2,
};

fn format_metric(view: ViewKind, mode: SolverMode, stats: SimStats) -> (&'static str, String) {
    match (mode, view) {
        (SolverMode::Compressible, ViewKind::Velocity) => {
            ("max", format!("{:.2} c₀", stats.max_speed))
        }
        (SolverMode::Compressible, ViewKind::Vorticity) => ("ω", format!("{:.1}", stats.max_vort)),
        (_, ViewKind::Tracer) => ("smoke", format!("{:.2}", stats.max_smoke)),
        (_, ViewKind::Velocity) => ("max", format!("{:.2} u/s", stats.max_speed)),
        (_, ViewKind::Pressure) => ("Δp", format!("{:.3}", stats.max_pressure)),
        (_, ViewKind::Vorticity) => ("peak", format!("{:.1} ω", stats.max_vort)),
        (_, ViewKind::Temperature) => (
            "range",
            format!("{:+.1} … {:+.1}", stats.min_temp, stats.max_temp),
        ),
    }
}

pub fn draw_diag_rail(
    ctx: &Context,
    layout: &WorkspaceLayout,
    views: &ViewLayoutState,
    solver_mode: SolverMode,
    stats: SimStats,
    actions: &mut Vec<UiAction>,
) {
    let Some(rail) = layout.diag_rail else {
        return;
    };
    let rail_rect = rail.to_egui();

    Area::new(Id::unique("diag_rail"))
        .fixed_pos(rail_rect.min)
        .order(Order::Middle)
        .show(ctx, |ui| {
            ui.set_min_size(rail_rect.size());
            ui.set_max_size(rail_rect.size());
            let painter = ui.painter();

            if let (Some(first), Some(last)) = (layout.diag_cards[0], layout.diag_cards[3]) {
                let top_strip =
                    egui::Rect::from_min_max(rail_rect.min, pos2(rail_rect.max.x, first.y));
                let bot_strip =
                    egui::Rect::from_min_max(pos2(rail_rect.min.x, last.bottom()), rail_rect.max);
                painter.rect_filled(
                    top_strip,
                    CornerRadius {
                        nw: 16,
                        ne: 16,
                        sw: 0,
                        se: 0,
                    },
                    theme::BG_SURFACE,
                );
                painter.rect_filled(
                    bot_strip,
                    CornerRadius {
                        nw: 0,
                        ne: 0,
                        sw: 16,
                        se: 16,
                    },
                    theme::BG_SURFACE,
                );

                let left_strip = egui::Rect::from_min_max(
                    pos2(rail_rect.min.x, first.y),
                    pos2(first.x, last.bottom()),
                );
                let right_strip = egui::Rect::from_min_max(
                    pos2(first.right(), first.y),
                    pos2(rail_rect.max.x, last.bottom()),
                );
                painter.rect_filled(left_strip, CornerRadius::ZERO, theme::BG_SURFACE);
                painter.rect_filled(right_strip, CornerRadius::ZERO, theme::BG_SURFACE);

                for pair in layout.diag_cards.windows(2) {
                    if let [Some(a), Some(b)] = pair {
                        let gap_rect =
                            egui::Rect::from_min_max(pos2(a.x, a.bottom()), pos2(a.right(), b.y));
                        painter.rect_filled(gap_rect, CornerRadius::ZERO, theme::BG_SURFACE);
                    }
                }
            }
            painter.rect_stroke(
                rail_rect,
                CornerRadius::same(16),
                Stroke::new(1.0, theme::LINE),
                StrokeKind::Middle,
            );

            painter.text(
                pos2(rail_rect.min.x + 12.0, rail_rect.min.y + 14.0),
                Align2::LEFT_TOP,
                "DIAGNOSTICS",
                FontId::monospace(9.0),
                theme::FAINT,
            );
            painter.text(
                pos2(rail_rect.min.x + 12.0, rail_rect.min.y + 27.0),
                Align2::LEFT_TOP,
                "Live fields",
                FontId::proportional(13.0),
                theme::TEXT,
            );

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
                let border_color = if resp.hovered() {
                    theme::ACCENT_STROKE
                } else {
                    theme::LINE
                };
                painter.rect_stroke(
                    card_rect,
                    CornerRadius::same(12),
                    Stroke::new(1.0, border_color),
                    StrokeKind::Middle,
                );

                let bot_bar = egui::Rect::from_min_max(
                    pos2(card_rect.min.x, card_rect.max.y - 26.0),
                    card_rect.max,
                );
                painter.rect_filled(
                    bot_bar,
                    CornerRadius {
                        nw: 0,
                        ne: 0,
                        sw: 12,
                        se: 12,
                    },
                    Color32::from_rgba_unmultiplied_const(4, 7, 12, 175),
                );

                painter.text(
                    pos2(card_rect.min.x + 10.0, card_rect.min.y + 9.0),
                    Align2::LEFT_TOP,
                    view.card_name_for(solver_mode),
                    FontId::proportional(11.0),
                    theme::TEXT,
                );
                painter.text(
                    pos2(card_rect.max.x - 10.0, card_rect.min.y + 10.0),
                    Align2::RIGHT_TOP,
                    view.card_index(),
                    FontId::monospace(9.0),
                    theme::MUTED,
                );

                let (metric_k, metric_v) = format_metric(view, solver_mode, stats);
                painter.text(
                    pos2(card_rect.min.x + 10.0, card_rect.max.y - 8.0),
                    Align2::LEFT_BOTTOM,
                    metric_k,
                    FontId::monospace(9.0),
                    theme::MUTED,
                );
                painter.text(
                    pos2(card_rect.max.x - 10.0, card_rect.max.y - 8.0),
                    Align2::RIGHT_BOTTOM,
                    metric_v,
                    FontId::monospace(9.5),
                    theme::TEXT,
                );
            }

            painter.text(
                pos2(rail_rect.min.x + 12.0, rail_rect.max.y - 12.0),
                Align2::LEFT_BOTTOM,
                "Click any view to swap",
                FontId::proportional(10.0),
                theme::FAINT,
            );
        });
}
