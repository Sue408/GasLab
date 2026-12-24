use egui::{
    Align2, Area, Context, CornerRadius, FontId, Frame, Id, Margin, Order, RichText, Sense, Stroke,
    StrokeKind, pos2, vec2,
};

use crate::config::{CanvasStyle, SolverMode, ViewKind, ViewLayoutState};
use crate::fluid::fields::SimStats;
use crate::layout::WorkspaceLayout;
use crate::ui::colorbar::draw_colorbar;
use crate::ui::icons::{self, Icon};
use crate::ui::state::UiAction;
use crate::ui::theme::{Palette, font_semibold};

#[allow(clippy::too_many_arguments)]
pub fn draw_canvas_hud(
    ctx: &Context,
    layout: &WorkspaceLayout,
    views: &ViewLayoutState,
    solver_mode: SolverMode,
    canvas_style: CanvasStyle,
    experiment_note: &str,
    note_open: bool,
    clean_view: bool,
    toast_msg: Option<&str>,
    stats: SimStats,
    domain_m: f32,
    pal: Palette,
    actions: &mut Vec<UiAction>,
) {
    let sim = layout.sim_viewport.to_egui();

    let dot_col = if solver_mode == SolverMode::Compressible {
        pal.mach
    } else {
        pal.accent
    };

    // Top-left: main view badge + Lucide Help toggle for Experiment Note (hidden in Clean View)
    if !clean_view {
        Area::new(Id::unique("view_badge"))
            .fixed_pos(pos2(sim.min.x + 10.0, sim.min.y + 10.0))
            .order(Order::Middle)
            .show(ctx, |ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 6.0;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        let badge_txt = views.main.badge_label_for(solver_mode);
                        let galley = ui.painter().layout_no_wrap(
                            badge_txt.to_owned(),
                            FontId::monospace(11.0),
                            pal.overlay_text,
                        );
                        let bw = galley.size().x + 24.0;
                        let (br, bresp) = ui.allocate_exact_size(vec2(bw, 24.0), Sense::click());
                        let p = ui.painter();
                        p.rect_filled(br, CornerRadius::same(3), pal.overlay_bg);
                        p.rect_stroke(
                            br,
                            CornerRadius::same(3),
                            Stroke::new(1.0, pal.overlay_stroke),
                            StrokeKind::Inside,
                        );
                        p.circle_filled(pos2(br.min.x + 9.0, br.center().y), 2.8, dot_col);
                        p.galley(
                            pos2(br.min.x + 17.0, br.center().y - galley.size().y * 0.5),
                            galley,
                            pal.overlay_text,
                        );
                        if bresp.double_clicked() {
                            actions.push(UiAction::RestoreTracer);
                        }
                        bresp.on_hover_text("Double-click or press 0 to return to Tracer view");

                        if !experiment_note.is_empty() {
                            let (qr, qresp) =
                                ui.allocate_exact_size(vec2(24.0, 24.0), Sense::click());
                            let p = ui.painter();
                            p.rect_filled(qr, CornerRadius::same(3), pal.overlay_bg);
                            p.rect_stroke(
                                qr,
                                CornerRadius::same(3),
                                Stroke::new(
                                    1.0,
                                    if note_open {
                                        dot_col
                                    } else {
                                        pal.overlay_stroke
                                    },
                                ),
                                StrokeKind::Inside,
                            );
                            icons::paint_icon(
                                p,
                                qr.center(),
                                14.0,
                                Icon::Help,
                                if note_open { dot_col } else { pal.overlay_text },
                            );
                            if qresp.clicked() {
                                actions.push(UiAction::ToggleNote);
                            }
                            qresp.on_hover_text("Toggle experiment guide note");
                        }
                    });

                    if note_open && !experiment_note.is_empty() && sim.width() >= 320.0 {
                        let note_w = (sim.width() * 0.58).clamp(220.0, 340.0);
                        Frame::NONE
                            .fill(pal.overlay_bg)
                            .stroke(Stroke::new(1.0, pal.overlay_stroke))
                            .corner_radius(CornerRadius::same(3))
                            .inner_margin(Margin::symmetric(10, 8))
                            .show(ui, |ui| {
                                ui.set_max_width(note_w);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("TRY THIS")
                                            .font(font_semibold(10.5))
                                            .color(dot_col),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let (cr, cresp) = ui.allocate_exact_size(
                                                vec2(18.0, 18.0),
                                                Sense::click(),
                                            );
                                            icons::paint_icon(
                                                ui.painter(),
                                                cr.center(),
                                                12.0,
                                                Icon::Close,
                                                if cresp.hovered() {
                                                    pal.overlay_text
                                                } else {
                                                    pal.muted
                                                },
                                            );
                                            if cresp.clicked() {
                                                actions.push(UiAction::ToggleNote);
                                            }
                                        },
                                    );
                                });
                                ui.add_space(2.0);
                                ui.label(
                                    RichText::new(experiment_note)
                                        .size(11.5)
                                        .color(pal.overlay_text),
                                );
                            });
                    }
                });
            });
    }

    // Top-center subtle status toast (non-blocking, auto-fades)
    if let Some(msg) = toast_msg {
        Area::new(Id::unique("status_toast"))
            .fixed_pos(pos2(
                layout.center_stage.x + layout.center_stage.w * 0.5,
                sim.min.y + 10.0,
            ))
            .pivot(Align2::CENTER_TOP)
            .order(Order::Foreground)
            .interactable(false)
            .show(ctx, |ui| {
                Frame::NONE
                    .fill(pal.overlay_bg)
                    .stroke(Stroke::new(1.0, pal.overlay_stroke))
                    .corner_radius(CornerRadius::same(3))
                    .inner_margin(Margin::symmetric(12, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let (dr, _) = ui.allocate_exact_size(vec2(7.0, 7.0), Sense::hover());
                            ui.painter().circle_filled(dr.center(), 2.8, dot_col);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(msg).size(11.5).color(pal.overlay_text),
                                )
                                .wrap_mode(egui::TextWrapMode::Extend),
                            );
                        });
                    });
            });
    }

    // Bottom-right: compact scientific Colorbar on diagnostic views (hidden in Clean View)
    if !clean_view && views.main != ViewKind::Tracer && sim.width() >= 220.0 {
        draw_colorbar(
            ctx,
            sim,
            views.main,
            solver_mode,
            canvas_style,
            stats,
            domain_m,
            pal,
        );
    }
}
