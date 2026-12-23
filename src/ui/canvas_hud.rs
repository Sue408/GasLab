use egui::{
    Align2, Area, Color32, Context, CornerRadius, FontId, Frame, Id, Margin, Order, Rect, RichText,
    Sense, Stroke, StrokeKind, pos2, vec2,
};

use crate::config::{SolverMode, ViewKind, ViewLayoutState};
use crate::fluid::fields::SimStats;
use crate::layout::WorkspaceLayout;
use crate::scales::{
    comp_pressure_kpa, comp_temp_k, format_live_probe, low_mach_dp_pa, low_mach_temp_c,
};
use crate::ui::icons::{self, Icon};
use crate::ui::state::{ChamberOpticalMode, UiAction};
use crate::ui::theme::{Palette, font_semibold};

#[allow(clippy::too_many_arguments)]
pub fn draw_canvas_hud(
    ctx: &Context,
    layout: &WorkspaceLayout,
    views: &ViewLayoutState,
    solver_mode: SolverMode,
    chamber_mode: ChamberOpticalMode,
    experiment_note: &str,
    note_open: bool,
    toast_msg: Option<&str>,
    stats: SimStats,
    domain_m: f32,
    pal: Palette,
    actions: &mut Vec<UiAction>,
) {
    let sim = layout.sim_viewport.to_egui();
    let is_light = chamber_mode.is_light();

    let dot_col = if solver_mode == SolverMode::Compressible {
        pal.mach
    } else {
        pal.accent
    };

    // Top-left: main view badge + Lucide Help toggle for Experiment Note
    Area::new(Id::unique("view_badge"))
        .fixed_pos(pos2(sim.min.x + 12.0, sim.min.y + 12.0))
        .order(Order::Middle)
        .show(ctx, |ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 8.0;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let badge_txt = views.main.badge_label_for(solver_mode);
                    let galley = ui.painter().layout_no_wrap(
                        badge_txt.to_owned(),
                        FontId::monospace(11.5),
                        pal.overlay_text,
                    );
                    let bw = galley.size().x + 28.0;
                    let (br, bresp) = ui.allocate_exact_size(vec2(bw, 28.0), Sense::click());
                    let p = ui.painter();
                    p.rect_filled(br, CornerRadius::same(6), pal.overlay_bg);
                    p.rect_stroke(
                        br,
                        CornerRadius::same(6),
                        Stroke::new(1.0, pal.overlay_stroke),
                        StrokeKind::Inside,
                    );
                    p.circle_filled(pos2(br.min.x + 11.0, br.center().y), 3.2, dot_col);
                    p.galley(
                        pos2(br.min.x + 20.0, br.center().y - galley.size().y * 0.5),
                        galley,
                        pal.overlay_text,
                    );
                    if bresp.double_clicked() {
                        actions.push(UiAction::RestoreTracer);
                    }
                    bresp.on_hover_text("Double-click or press 0 to return to Tracer view");

                    if !experiment_note.is_empty() {
                        let (qr, qresp) = ui.allocate_exact_size(vec2(28.0, 28.0), Sense::click());
                        let p = ui.painter();
                        p.rect_filled(qr, CornerRadius::same(6), pal.overlay_bg);
                        p.rect_stroke(
                            qr,
                            CornerRadius::same(6),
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
                            15.0,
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
                    let note_w = (sim.width() * 0.62).clamp(220.0, 360.0);
                    Frame::NONE
                        .fill(pal.overlay_bg)
                        .stroke(Stroke::new(1.0, pal.overlay_stroke))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(12, 9))
                        .show(ui, |ui| {
                            ui.set_max_width(note_w);
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("TRY THIS")
                                        .font(font_semibold(11.0))
                                        .color(dot_col),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let (cr, cresp) = ui
                                            .allocate_exact_size(vec2(20.0, 20.0), Sense::click());
                                        icons::paint_icon(
                                            ui.painter(),
                                            cr.center(),
                                            13.0,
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
                                    .size(12.0)
                                    .color(pal.overlay_text),
                            );
                        });
                }
            });
        });

    // Top-center subtle status toast (non-blocking, placed cleanly below the top Telemetry Strip)
    if let Some(msg) = toast_msg {
        Area::new(Id::unique("status_toast"))
            .fixed_pos(pos2(
                layout.center_stage.x + layout.center_stage.w * 0.5,
                sim.min.y + 12.0,
            ))
            .pivot(Align2::CENTER_TOP)
            .order(Order::Foreground)
            .interactable(false)
            .show(ctx, |ui| {
                Frame::NONE
                    .fill(pal.overlay_bg)
                    .stroke(Stroke::new(1.0, pal.overlay_stroke))
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(Margin::symmetric(14, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let (dr, _) = ui.allocate_exact_size(vec2(7.0, 7.0), Sense::hover());
                            ui.painter().circle_filled(dr.center(), 3.0, dot_col);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(msg).size(12.0).color(pal.overlay_text),
                                )
                                .wrap_mode(egui::TextWrapMode::Extend),
                            );
                        });
                    });
            });
    }

    // Bottom-left: live scientific cursor physics probe (single-line, never wraps)
    if let Some(probe_txt) = format_live_probe(stats, solver_mode, domain_m) {
        Area::new(Id::unique("live_physics_probe"))
            .fixed_pos(pos2(sim.min.x + 12.0, sim.max.y - 12.0))
            .pivot(Align2::LEFT_BOTTOM)
            .order(Order::Middle)
            .interactable(false)
            .show(ctx, |ui| {
                Frame::NONE
                    .fill(pal.overlay_bg)
                    .stroke(Stroke::new(1.0, pal.overlay_stroke))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(probe_txt)
                                    .monospace()
                                    .size(11.5)
                                    .color(pal.overlay_text),
                            )
                            .wrap_mode(egui::TextWrapMode::Extend),
                        );
                    });
            });
    }

    // Bottom-right: compact scientific Colorbar on diagnostic views
    if views.main != ViewKind::Tracer && sim.width() >= 220.0 {
        draw_colorbar(
            ctx,
            sim,
            views.main,
            solver_mode,
            is_light,
            stats,
            domain_m,
            pal,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_colorbar(
    ctx: &Context,
    sim: Rect,
    view: ViewKind,
    mode: SolverMode,
    is_light: bool,
    stats: SimStats,
    domain_m: f32,
    pal: Palette,
) {
    let (min_lbl, mid_lbl, max_lbl, mark_t) = colorbar_ticks(view, mode, stats, domain_m);

    Area::new(Id::unique("scientific_colorbar"))
        .fixed_pos(pos2(sim.max.x - 12.0, sim.max.y - 12.0))
        .pivot(Align2::RIGHT_BOTTOM)
        .order(Order::Middle)
        .interactable(false)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(pal.overlay_bg)
                .stroke(Stroke::new(1.0, pal.overlay_stroke))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    let bar_w = 148.0;
                    let bar_h = 8.0;
                    let (bar_r, _) = ui.allocate_exact_size(vec2(bar_w, bar_h), Sense::hover());
                    let (lbl_r, _) = ui.allocate_exact_size(vec2(bar_w, 14.0), Sense::hover());
                    let painter = ui.painter();
                    let steps = 28usize;
                    let seg_w = bar_w / steps as f32;
                    for i in 0..steps {
                        let t = (i as f32 + 0.5) / steps as f32;
                        let c = sample_colorbar(view, mode, is_light, t);
                        let seg = Rect::from_min_size(
                            pos2(bar_r.min.x + i as f32 * seg_w, bar_r.min.y),
                            vec2(seg_w + 0.6, bar_h),
                        );
                        painter.rect_filled(seg, CornerRadius::ZERO, c);
                    }
                    if let Some(mt) = mark_t {
                        let mx = bar_r.min.x + mt * bar_w;
                        painter.line_segment(
                            [pos2(mx, bar_r.min.y - 1.0), pos2(mx, bar_r.max.y + 1.0)],
                            Stroke::new(1.5, Color32::WHITE),
                        );
                    }
                    painter.rect_stroke(
                        bar_r,
                        CornerRadius::ZERO,
                        Stroke::new(
                            0.8,
                            Color32::from_rgba_unmultiplied_const(255, 255, 255, 70),
                        ),
                        StrokeKind::Inside,
                    );

                    let font = FontId::monospace(10.5);
                    let col = pal.overlay_text;
                    painter.text(
                        pos2(lbl_r.min.x, lbl_r.center().y),
                        Align2::LEFT_CENTER,
                        min_lbl,
                        font.clone(),
                        col,
                    );
                    painter.text(
                        pos2(lbl_r.center().x, lbl_r.center().y),
                        Align2::CENTER_CENTER,
                        mid_lbl,
                        font.clone(),
                        col,
                    );
                    painter.text(
                        pos2(lbl_r.max.x, lbl_r.center().y),
                        Align2::RIGHT_CENTER,
                        max_lbl,
                        font,
                        col,
                    );
                });
        });
}

fn colorbar_ticks(
    view: ViewKind,
    mode: SolverMode,
    stats: SimStats,
    domain_m: f32,
) -> (String, String, String, Option<f32>) {
    match (mode, view) {
        (SolverMode::Compressible, ViewKind::Velocity) => {
            ("0.0".into(), "Ma 1.0".into(), "2.6".into(), Some(1.0 / 2.6))
        }
        (SolverMode::Compressible, ViewKind::Pressure) => {
            let p = stats.max_pressure.max(0.05);
            (
                format!("{:.0}", comp_pressure_kpa(-p)),
                "101".into(),
                format!("{:.0} kPa", comp_pressure_kpa(p)),
                None,
            )
        }
        (SolverMode::Compressible, ViewKind::Vorticity) => {
            ("−∇ρ".into(), "0".into(), "+∇ρ".into(), None)
        }
        (SolverMode::Compressible, ViewKind::Temperature) => {
            let t = stats.min_temp.abs().max(stats.max_temp.abs()).max(0.25);
            (
                format!("{:.0}", comp_temp_k(-t)),
                "293".into(),
                format!("{:.0} K", comp_temp_k(t)),
                None,
            )
        }
        (_, ViewKind::Velocity) => {
            let max_s = stats.max_speed.max(0.25) * domain_m;
            (
                "0".into(),
                format!("{:.2}", max_s * 0.5),
                format!("{max_s:.2} m/s"),
                None,
            )
        }
        (_, ViewKind::Pressure) => {
            let p = low_mach_dp_pa(stats.max_pressure.max(0.05), domain_m);
            (format!("-{p:.2}"), "0".into(), format!("+{p:.2} Pa"), None)
        }
        (_, ViewKind::Vorticity) => {
            let w = stats.max_vort.max(1.0);
            (format!("-{w:.0}"), "0".into(), format!("+{w:.0} s⁻¹"), None)
        }
        (_, ViewKind::Temperature) => {
            let t = stats.min_temp.abs().max(stats.max_temp.abs()).max(0.5);
            (
                format!("{:.0}", low_mach_temp_c(-t)),
                "20".into(),
                format!("{:.0} °C", low_mach_temp_c(t)),
                None,
            )
        }
        (_, ViewKind::Tracer) => ("".into(), "".into(), "".into(), None),
    }
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let k = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * k,
        a[1] + (b[1] - a[1]) * k,
        a[2] + (b[2] - a[2]) * k,
    ]
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn rgb_u8(c: [f32; 3]) -> Color32 {
    Color32::from_rgb(
        (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

fn sample_colorbar(view: ViewKind, mode: SolverMode, is_light: bool, t: f32) -> Color32 {
    let paper = [0.978, 0.974, 0.960];
    let dark_mid = [0.04, 0.06, 0.09];
    let c = match (mode, view) {
        (SolverMode::Compressible, ViewKind::Velocity) => {
            let m = t * 2.6;
            if is_light {
                let sub = mix3([0.955, 0.962, 0.975], [0.12, 0.52, 0.84], m / 0.92);
                let sup0 = mix3(
                    [0.95, 0.56, 0.12],
                    [0.78, 0.11, 0.16],
                    smoothstep(1.02, 1.85, m),
                );
                let sup = mix3(sup0, [0.42, 0.04, 0.16], smoothstep(1.85, 2.6, m));
                if m < 1.0 { sub } else { sup }
            } else {
                let c0 = mix3([0.03, 0.05, 0.11], [0.10, 0.56, 0.84], m / 0.85);
                let c1 = mix3(c0, [0.88, 0.96, 0.98], smoothstep(0.82, 1.02, m));
                let c2 = mix3(c1, [0.97, 0.54, 0.16], smoothstep(1.02, 1.65, m));
                mix3(c2, [0.99, 0.92, 0.55], smoothstep(1.65, 2.6, m))
            }
        }
        (SolverMode::Compressible, ViewKind::Vorticity) => {
            let v = if is_light {
                0.08 + 0.88 * t
            } else {
                0.06 + 0.86 * t
            };
            [v, v, v]
        }
        (_, ViewKind::Velocity) => {
            if is_light {
                let c0 = mix3([0.965, 0.968, 0.960], [0.14, 0.62, 0.58], t * 2.1);
                let c1 = mix3(c0, [0.14, 0.32, 0.72], smoothstep(0.35, 0.72, t));
                mix3(c1, [0.82, 0.22, 0.12], smoothstep(0.68, 1.0, t))
            } else {
                let lo = mix3([0.03, 0.04, 0.07], [0.86, 0.17, 0.22], t * 1.8);
                mix3(lo, [0.98, 0.88, 0.30], smoothstep(0.48, 1.0, t))
            }
        }
        (_, ViewKind::Pressure) => {
            let v = t * 2.0 - 1.0;
            let (m, n, p) = if is_light {
                (paper, [0.14, 0.42, 0.84], [0.84, 0.16, 0.26])
            } else {
                (dark_mid, [0.24, 0.64, 0.96], [0.96, 0.32, 0.42])
            };
            if v < 0.0 {
                mix3(m, n, -v)
            } else {
                mix3(m, p, v)
            }
        }
        (_, ViewKind::Vorticity) => {
            let v = t * 2.0 - 1.0;
            let (m, n, p) = if is_light {
                (paper, [0.42, 0.20, 0.76], [0.84, 0.46, 0.06])
            } else {
                ([0.04, 0.05, 0.08], [0.64, 0.36, 0.94], [0.96, 0.78, 0.28])
            };
            if v < 0.0 {
                mix3(m, n, -v)
            } else {
                mix3(m, p, v)
            }
        }
        (_, ViewKind::Temperature) => {
            let v = t * 2.0 - 1.0;
            let (m, n, p) = if is_light {
                (paper, [0.06, 0.50, 0.82], [0.88, 0.26, 0.08])
            } else {
                (dark_mid, [0.34, 0.78, 0.98], [0.98, 0.42, 0.48])
            };
            if v < 0.0 {
                mix3(m, n, -v)
            } else {
                mix3(m, p, v)
            }
        }
        (_, ViewKind::Tracer) => paper,
    };
    rgb_u8(c)
}
