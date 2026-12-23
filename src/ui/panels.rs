use egui::{
    Area, Context, CornerRadius, Frame, Id, Margin, Order, RichText, ScrollArea, Stroke,
    StrokeKind, pos2, vec2,
};

use crate::config::SolverMode;
use crate::fluid::boundary::{BoundaryConfig, BoundaryKind, InflowMode};
use crate::layout::WorkspaceLayout;
use crate::scales::{DT_SCALE_K, HEAT_SOURCE_RATE_SIM, format_inflow_setting_explicit};
use crate::scene::{SceneObjects, Selection};
use crate::tool::{SolidShapeKind, ToolKind, ToolState, TracerBrushMode};
use crate::ui::color_picker::draw_smoke_color_picker;
use crate::ui::icons::{self, Icon};
use crate::ui::inspector::{
    draw_emitter_create_cards, draw_selected_boundary, draw_selected_emitter, draw_selected_solid,
};
use crate::ui::state::UiAction;
use crate::ui::theme::{Palette, font_semibold};
use crate::ui::widgets::{action_btn, seg_btn, segmented_pair, slider_row, surface_card};

#[allow(clippy::too_many_arguments)]
pub fn draw_left_pane(
    ctx: &Context,
    layout: &WorkspaceLayout,
    solver_mode: SolverMode,
    domain_m: f32,
    time_sec: f32,
    tool: &mut ToolState,
    scene: &mut SceneObjects,
    pal: Palette,
    actions: &mut Vec<UiAction>,
) {
    let Some(pane) = layout.left_pane else {
        return;
    };
    let rect = pane.to_egui();
    let sim = layout.sim_viewport.to_egui();
    let is_comp = solver_mode == SolverMode::Compressible;

    Area::new(Id::unique("left_split_pane"))
        .fixed_pos(rect.min)
        .order(Order::Middle)
        .show(ctx, |ui| {
            ui.set_min_size(rect.size());
            ui.set_max_size(rect.size());

            let header_h = 54.0;
            let header_rect =
                egui::Rect::from_min_size(rect.min, vec2(rect.width() - 1.0, header_h));
            let footer_h = 52.0;
            let footer_rect = egui::Rect::from_min_max(
                pos2(rect.min.x, rect.max.y - footer_h),
                pos2(rect.max.x - 1.0, rect.max.y),
            );
            {
                let painter = ui.painter();
                painter.rect_filled(rect, CornerRadius::ZERO, pal.pane);
                painter.rect_filled(footer_rect, CornerRadius::ZERO, pal.surface);
                painter.line_segment(
                    [
                        pos2(rect.max.x - 0.5, rect.min.y),
                        pos2(rect.max.x - 0.5, rect.max.y),
                    ],
                    Stroke::new(1.0, pal.hairline),
                );
                painter.line_segment(
                    [
                        pos2(header_rect.min.x, header_rect.max.y - 0.5),
                        pos2(header_rect.max.x, header_rect.max.y - 0.5),
                    ],
                    Stroke::new(1.0, pal.hairline),
                );
                painter.line_segment(
                    [
                        pos2(footer_rect.min.x, footer_rect.min.y + 0.5),
                        pos2(footer_rect.max.x, footer_rect.min.y + 0.5),
                    ],
                    Stroke::new(1.0, pal.hairline),
                );
            }

            // Header with crisp Lucide tool badge + title & regime subtitle
            ui.scope_builder(egui::UiBuilder::new().max_rect(header_rect), |ui| {
                Frame::NONE
                    .inner_margin(Margin::symmetric(14, 10))
                    .show(ui, |ui| {
                        ui.horizontal_centered(|ui| {
                            ui.spacing_mut().item_spacing.x = 10.0;
                            let (icon_r, _) =
                                ui.allocate_exact_size(vec2(32.0, 32.0), egui::Sense::hover());
                            let badge_fill = if is_comp {
                                pal.mach_soft
                            } else {
                                pal.accent_soft
                            };
                            let badge_fg = if is_comp { pal.mach } else { pal.accent };
                            let badge_stroke = if is_comp {
                                pal.mach_stroke
                            } else {
                                pal.accent_stroke
                            };
                            let p = ui.painter();
                            p.rect_filled(icon_r, CornerRadius::same(8), badge_fill);
                            p.rect_stroke(
                                icon_r,
                                CornerRadius::same(8),
                                Stroke::new(1.0, badge_stroke),
                                StrokeKind::Inside,
                            );
                            icons::paint_icon(
                                p,
                                icon_r.center(),
                                17.0,
                                Icon::for_tool(tool.active),
                                badge_fg,
                            );

                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 1.0;
                                ui.label(
                                    RichText::new(tool.active.title())
                                        .font(font_semibold(14.5))
                                        .color(pal.text),
                                );
                                let sub = if is_comp {
                                    "Supersonic · Euler"
                                } else {
                                    "Low-Mach · Thermal"
                                };
                                ui.label(RichText::new(sub).size(11.5).color(pal.faint));
                            });
                        });
                    });
            });

            // Single unified context-aware control tip strip (eliminates duplicate body pills)
            ui.scope_builder(egui::UiBuilder::new().max_rect(footer_rect), |ui| {
                Frame::NONE
                    .inner_margin(Margin::symmetric(14, 8))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(tool.active.context_hint(tool.tracer_mode, solver_mode))
                                .size(11.5)
                                .color(pal.muted),
                        );
                    });
            });

            // Scrollable Material surface-card body
            let body_rect = egui::Rect::from_min_max(
                pos2(rect.min.x, rect.min.y + header_h),
                pos2(rect.max.x - 1.0, rect.max.y - footer_h),
            );
            ui.scope_builder(egui::UiBuilder::new().max_rect(body_rect), |ui| {
                Frame::NONE
                    .inner_margin(Margin::symmetric(12, 12))
                    .show(ui, |ui| {
                        ScrollArea::vertical()
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 10.0;
                                draw_tool_body(
                                    ui,
                                    pal,
                                    solver_mode,
                                    domain_m,
                                    time_sec,
                                    tool,
                                    scene,
                                    sim.width(),
                                    actions,
                                );
                            });
                    });
            });
        });
}

#[allow(clippy::too_many_arguments)]
fn draw_tool_body(
    ui: &mut egui::Ui,
    pal: Palette,
    solver_mode: SolverMode,
    domain_m: f32,
    time_sec: f32,
    tool: &mut ToolState,
    scene: &mut SceneObjects,
    sim_width: f32,
    actions: &mut Vec<UiAction>,
) {
    let is_comp = solver_mode == SolverMode::Compressible;
    let px_to_cm = |px: f32| (px / sim_width.max(1.0)) * domain_m * 100.0;

    match tool.active {
        ToolKind::Tracer => {
            // Section 1: Medium (Smoke vs Fuel as sibling media, not Fuel under Tracer)
            let show_smoke_color = is_comp || tool.tracer_mode == TracerBrushMode::Smoke;
            if !is_comp {
                let badge = match tool.tracer_mode {
                    TracerBrushMode::Smoke => "Tracer",
                    TracerBrushMode::Fuel => "Combustible",
                };
                surface_card(ui, pal, "Medium", Some(badge), |ui| {
                    segmented_pair(
                        ui,
                        pal,
                        ("Smoke", TracerBrushMode::Smoke),
                        ("Fuel", TracerBrushMode::Fuel),
                        &mut tool.tracer_mode,
                    );
                });
            } else {
                surface_card(ui, pal, "Medium", Some("Streamlines"), |ui| {
                    ui.label(
                        RichText::new("Supersonic smoke traces streamlines. Fuel combustion is Low-Mach only.")
                            .size(11.5)
                            .color(pal.mach),
                    );
                });
            }

            // Section 2: Smoke Color (clearly separated card from Brush parameters)
            if show_smoke_color {
                let col_badge = tool.tracer_color.display_label();
                surface_card(ui, pal, "Smoke Color", Some(&col_badge), |ui| {
                    draw_smoke_color_picker(ui, pal, &mut tool.tracer_color, time_sec);
                });
            }

            // Section 3: Brush parameters
            surface_card(ui, pal, "Brush", None, |ui| {
                slider_row(
                    ui,
                    pal,
                    "Release",
                    format!("{:.2}", tool.tracer_release),
                    &mut tool.tracer_release,
                    0.0..=2.5,
                );
                slider_row(
                    ui,
                    pal,
                    "Radius",
                    format!("{:.1} cm", px_to_cm(tool.tracer_radius_px)),
                    &mut tool.tracer_radius_px,
                    6.0..=42.0,
                );
            });
        }
        ToolKind::Stir => {
            surface_card(ui, pal, "Momentum Brush", None, |ui| {
                slider_row(
                    ui,
                    pal,
                    "Impulse gain",
                    format!("{:.2}×", tool.stir_strength),
                    &mut tool.stir_strength,
                    0.0..=2.0,
                );
                slider_row(
                    ui,
                    pal,
                    "Radius",
                    format!("{:.1} cm", px_to_cm(tool.stir_radius_px)),
                    &mut tool.stir_radius_px,
                    8.0..=52.0,
                );
            });
        }
        ToolKind::Temperature => {
            let title = if is_comp {
                "Pressure Pulse"
            } else {
                "Thermal Brush"
            };
            let (p_lbl, p_val) = if is_comp {
                ("Pulse strength", format!("{:.2}×", tool.temp_power))
            } else {
                let rate = tool.temp_power * HEAT_SOURCE_RATE_SIM * DT_SCALE_K;
                ("Heat rate", format!("{rate:.0} K/s"))
            };
            surface_card(ui, pal, title, None, |ui| {
                slider_row(ui, pal, p_lbl, p_val, &mut tool.temp_power, 0.0..=2.5);
                slider_row(
                    ui,
                    pal,
                    "Radius",
                    format!("{:.1} cm", px_to_cm(tool.temp_radius_px)),
                    &mut tool.temp_radius_px,
                    8.0..=48.0,
                );
            });
        }
        ToolKind::Solid => {
            surface_card(
                ui,
                pal,
                "Create Shape",
                Some(tool.solid_shape.label()),
                |ui| {
                    let w3 = (ui.available_width() - 12.0) / 3.0;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        for k in [
                            SolidShapeKind::Circle,
                            SolidShapeKind::Rect,
                            SolidShapeKind::Capsule,
                        ] {
                            if seg_btn(ui, pal, k.label(), tool.solid_shape == k, vec2(w3, 28.0)) {
                                tool.solid_shape = k;
                            }
                        }
                    });
                    let w2 = (ui.available_width() - 6.0) * 0.5;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        for k in [SolidShapeKind::Wedge, SolidShapeKind::Airfoil] {
                            if seg_btn(ui, pal, k.label(), tool.solid_shape == k, vec2(w2, 28.0)) {
                                tool.solid_shape = k;
                            }
                        }
                    });
                    slider_row(
                        ui,
                        pal,
                        "Soft landing",
                        format!("{:.0} ms", tool.solid_soft_landing_ms),
                        &mut tool.solid_soft_landing_ms,
                        20.0..=300.0,
                    );
                },
            );
            draw_selected_solid(ui, pal, scene, domain_m);
        }
        ToolKind::Boundary => {
            surface_card(ui, pal, "Quick Layout", None, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let w = (ui.available_width() - 12.0) / 3.0;
                    let p = &scene.boundary.ports;
                    let full = |i: usize, k| p[i].kind == k && p[i].b0 == 0 && p[i].b1 == 64;
                    let is_wind = p.len() == 2
                        && full(0, BoundaryKind::Inflow)
                        && full(1, BoundaryKind::Outflow);
                    let is_open = p.len() == 1 && full(0, BoundaryKind::Outflow);
                    if seg_btn(ui, pal, "Closed", p.is_empty(), vec2(w, 28.0)) {
                        scene.reset_boundaries();
                    }
                    if seg_btn(ui, pal, "Wind", is_wind, vec2(w, 28.0)) {
                        scene.boundary = BoundaryConfig::wind_tunnel_mode(
                            tool.boundary_brush_speed,
                            tool.boundary_brush_mode,
                        );
                        scene.selection = Some(Selection::Boundary(0));
                    }
                    if seg_btn(ui, pal, "Open", is_open, vec2(w, 28.0)) {
                        scene.boundary = BoundaryConfig::open_top();
                        scene.selection = Some(Selection::Boundary(0));
                    }
                });
            });

            surface_card(
                ui,
                pal,
                "Port Brush",
                Some(tool.boundary_brush_kind.label()),
                |ui| {
                    segmented_pair(
                        ui,
                        pal,
                        ("Inflow", BoundaryKind::Inflow),
                        ("Outflow", BoundaryKind::Outflow),
                        &mut tool.boundary_brush_kind,
                    );
                    slider_row(
                        ui,
                        pal,
                        "Span width",
                        format!("{:.0} cm", tool.boundary_brush_pct * domain_m),
                        &mut tool.boundary_brush_pct,
                        5.0..=100.0,
                    );
                    if is_comp {
                        segmented_pair(
                            ui,
                            pal,
                            ("Plenum", InflowMode::TotalPressurePlenum),
                            ("Mach", InflowMode::MachFreestream),
                            &mut tool.boundary_brush_mode,
                        );
                    }
                    if scene.selected_boundary_port().is_none() {
                        let lbl = if is_comp { "Inlet" } else { "Inflow" };
                        let speed_max = if is_comp
                            && tool.boundary_brush_mode == InflowMode::TotalPressurePlenum
                        {
                            1.15
                        } else {
                            2.50
                        };
                        slider_row(
                            ui,
                            pal,
                            lbl,
                            format_inflow_setting_explicit(
                                tool.boundary_brush_speed,
                                solver_mode,
                                tool.boundary_brush_mode,
                                domain_m,
                            ),
                            &mut tool.boundary_brush_speed,
                            0.10..=speed_max,
                        );
                    }
                    if scene.boundary.inflow_blocked_by_no_outflow() {
                        ui.label(
                            RichText::new("Add an Outflow opening to allow steady flow.")
                                .size(11.5)
                                .color(pal.mach),
                        );
                    }
                },
            );

            draw_selected_boundary(ui, pal, solver_mode, domain_m, tool, scene);
        }
        ToolKind::Emitter => {
            let emitter_count = scene.emitters.len();
            if scene.selected_emitter_idx().is_some() {
                draw_selected_emitter(ui, pal, solver_mode, scene, sim_width, time_sec);
            } else {
                draw_emitter_create_cards(ui, pal, solver_mode, tool, emitter_count, time_sec);
            }

            if emitter_count > 0
                && action_btn(
                    ui,
                    pal,
                    Some(Icon::Trash),
                    &format!("Clear all emitters ({emitter_count})"),
                    vec2(ui.available_width(), 30.0),
                    true,
                )
            {
                actions.push(UiAction::ClearEmitters);
            }
        }
    }
}
