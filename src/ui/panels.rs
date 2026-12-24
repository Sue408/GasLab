use egui::{
    Area, Context, CornerRadius, Frame, Id, Margin, Order, RichText, ScrollArea, Stroke,
    StrokeKind, pos2, vec2,
};

use crate::config::SolverMode;
use crate::fluid::boundary::{BoundaryKind, InflowMode};
use crate::fluid::fields::SimStats;
use crate::fluid::forces::SolidForceGpu;
use crate::layout::WorkspaceLayout;
use crate::scales::{DT_SCALE_K, HEAT_SOURCE_RATE_SIM, format_inflow_setting_explicit};
use crate::scene::{SceneObjects, Selection};
use crate::tool::{SolidShapeKind, ToolKind, ToolState, TracerBrushMode};
use crate::ui::color_picker::draw_smoke_color_picker;
use crate::ui::icons::{self, Icon};
use crate::ui::inspector::{
    draw_emitter_create_cards, draw_selected_boundary, draw_selected_emitter, draw_selected_solid,
};
use crate::ui::state::{SceneAction, ToolAction, UiAction};
use crate::ui::theme::{Palette, font_semibold};
use crate::ui::widgets::{action_btn, seg_btn, segmented_pair, slider_row, surface_card};

#[allow(clippy::too_many_arguments)]
pub fn draw_left_pane(
    ctx: &Context,
    layout: &WorkspaceLayout,
    solver_mode: SolverMode,
    domain_m: f32,
    time_sec: f32,
    tool: &ToolState,
    scene: &SceneObjects,
    stats: SimStats,
    selected_solid_force: Option<SolidForceGpu>,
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

            let header_h = 44.0;
            let header_rect =
                egui::Rect::from_min_size(rect.min, vec2(rect.width() - 1.0, header_h));
            {
                let painter = ui.painter();
                painter.rect_filled(rect, CornerRadius::ZERO, pal.pane);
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
            }

            // Resolve exclusive Inspector header when a scene object is selected
            let active_selection = if tool.active.is_scene_tool() {
                scene.selection
            } else {
                None
            };
            let (hdr_icon, hdr_title, hdr_sub) = match active_selection {
                Some(Selection::Solid(i)) if i < scene.shapes.len() => (
                    Icon::Shapes,
                    scene.shapes[i].label().to_owned(),
                    "Obstacle · Inspector".to_owned(),
                ),
                Some(Selection::Emitter(i)) if i < scene.emitters.len() => (
                    Icon::Radio,
                    scene.emitters[i].summary_label(),
                    "Emitter · Inspector".to_owned(),
                ),
                Some(Selection::Boundary(i)) if i < scene.boundary.ports.len() => {
                    let p = scene.boundary.ports[i];
                    (
                        Icon::Boundary,
                        format!("{} {}", p.edge.label(), p.kind.label()),
                        "Vent · Inspector".to_owned(),
                    )
                }
                _ => (
                    Icon::for_tool(tool.active),
                    tool.active.title().to_owned(),
                    if is_comp {
                        "Supersonic · Euler".to_owned()
                    } else {
                        "Low-Mach · Thermal".to_owned()
                    },
                ),
            };

            // Header with crisp Lucide badge + title & optional Deselect/Back button
            ui.scope_builder(egui::UiBuilder::new().max_rect(header_rect), |ui| {
                Frame::NONE
                    .inner_margin(Margin::symmetric(12, 6))
                    .show(ui, |ui| {
                        ui.horizontal_centered(|ui| {
                            ui.spacing_mut().item_spacing.x = 8.0;
                            let (icon_r, _) =
                                ui.allocate_exact_size(vec2(26.0, 26.0), egui::Sense::hover());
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
                            p.rect_filled(icon_r, CornerRadius::same(3), badge_fill);
                            p.rect_stroke(
                                icon_r,
                                CornerRadius::same(3),
                                Stroke::new(1.0, badge_stroke),
                                StrokeKind::Inside,
                            );
                            icons::paint_icon(p, icon_r.center(), 15.0, hdr_icon, badge_fg);

                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 1.0;
                                ui.label(
                                    RichText::new(&hdr_title)
                                        .font(font_semibold(14.0))
                                        .color(pal.text),
                                );
                                ui.label(RichText::new(&hdr_sub).size(11.0).color(pal.faint));
                            });

                            if active_selection.is_some() {
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let (cr, resp) = ui.allocate_exact_size(
                                            vec2(24.0, 24.0),
                                            egui::Sense::click(),
                                        );
                                        if resp.hovered() {
                                            ui.painter().rect_filled(
                                                cr,
                                                CornerRadius::same(3),
                                                pal.hover,
                                            );
                                        }
                                        icons::paint_icon(
                                            ui.painter(),
                                            cr.center(),
                                            13.0,
                                            Icon::Close,
                                            if resp.hovered() { pal.text } else { pal.muted },
                                        );
                                        if resp.on_hover_text("Done / Back (Esc)").clicked() {
                                            actions.push(UiAction::ClearSelection);
                                        }
                                    },
                                );
                            }
                        });
                    });
            });

            // Scrollable flat property sheet (control tip placed cleanly at the top)
            let body_rect = egui::Rect::from_min_max(
                pos2(rect.min.x, rect.min.y + header_h),
                pos2(rect.max.x - 1.0, rect.max.y),
            );
            let tip_text = match active_selection {
                Some(Selection::Solid(_)) => {
                    "Drag move/rotate · Wheel resize · Ctrl+C/V/D copy · Del remove · Esc back"
                }
                Some(Selection::Emitter(_)) => {
                    "Drag move/aim · Wheel radius · Ctrl+C/V/D copy · Del remove · Esc back"
                }
                Some(Selection::Boundary(_)) => "Adjust span/speed below · Del remove · Esc back",
                None => tool.active.context_hint(tool.tracer_mode, solver_mode),
            };
            ui.scope_builder(egui::UiBuilder::new().max_rect(body_rect), |ui| {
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
                                ui.spacing_mut().item_spacing.y = 8.0;
                                // Context-aware mouse control tip at the top of the inspector
                                Frame::NONE
                                    .fill(pal.dock)
                                    .stroke(Stroke::new(1.0, pal.hairline))
                                    .corner_radius(CornerRadius::same(3))
                                    .inner_margin(Margin::symmetric(9, 6))
                                    .show(ui, |ui| {
                                        ui.set_min_width(ui.available_width());
                                        ui.label(
                                            RichText::new(tip_text).size(11.0).color(pal.muted),
                                        );
                                    });
                                draw_tool_body(
                                    ui,
                                    pal,
                                    solver_mode,
                                    domain_m,
                                    time_sec,
                                    tool,
                                    scene,
                                    stats,
                                    selected_solid_force,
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
    tool: &ToolState,
    scene: &SceneObjects,
    stats: SimStats,
    selected_solid_force: Option<SolidForceGpu>,
    sim_width: f32,
    actions: &mut Vec<UiAction>,
) {
    let is_comp = solver_mode == SolverMode::Compressible;
    let px_to_cm = |px: f32| (px / sim_width.max(1.0)) * domain_m * 100.0;

    // Exclusive Inspector mode: whenever a scene object is selected under a scene tool,
    // show only that object's inspector (no stacked duplicate creation sliders).
    if tool.active.is_scene_tool()
        && let Some(sel) = scene.selection
    {
        match sel {
            Selection::Solid(_) => {
                draw_selected_solid(
                    ui,
                    pal,
                    scene,
                    solver_mode,
                    stats,
                    selected_solid_force,
                    domain_m,
                    actions,
                );
                return;
            }
            Selection::Emitter(_) => {
                draw_selected_emitter(ui, pal, solver_mode, scene, sim_width, time_sec, actions);
                return;
            }
            Selection::Boundary(_) => {
                draw_selected_boundary(ui, pal, solver_mode, domain_m, scene, actions);
                return;
            }
        }
    }

    match tool.active {
        ToolKind::Select => {
            surface_card(ui, pal, "Scene Objects", None, |ui| {
                ui.label(
                    RichText::new(
                        "Click any obstacle, emitter, or boundary vent on the chamber to inspect, drag, resize, or clone it.",
                    )
                    .size(11.5)
                    .color(pal.muted),
                );
                ui.add_space(4.0);
                crate::ui::widgets::label_row(
                    ui,
                    pal,
                    "Obstacles",
                    &format!("{}", scene.shapes.len()),
                );
                crate::ui::widgets::label_row(
                    ui,
                    pal,
                    "Emitters",
                    &format!("{}", scene.emitters.len()),
                );
                crate::ui::widgets::label_row(
                    ui,
                    pal,
                    "Boundary vents",
                    &format!("{}", scene.boundary.ports.len()),
                );
            });
            surface_card(ui, pal, "Quick Create", None, |ui| {
                let w = ui.available_width();
                if action_btn(
                    ui,
                    pal,
                    Some(Icon::Shapes),
                    "Add Obstacle (4)",
                    vec2(w, 28.0),
                    false,
                ) {
                    actions.push(UiAction::SelectTool(ToolKind::Solid));
                }
                if action_btn(
                    ui,
                    pal,
                    Some(Icon::Radio),
                    "Add Emitter (6)",
                    vec2(w, 28.0),
                    false,
                ) {
                    actions.push(UiAction::SelectTool(ToolKind::Emitter));
                }
                if action_btn(
                    ui,
                    pal,
                    Some(Icon::Boundary),
                    "Edit Vents (5)",
                    vec2(w, 28.0),
                    false,
                ) {
                    actions.push(UiAction::SelectTool(ToolKind::Boundary));
                }
            });
        }
        ToolKind::Tracer => {
            // Section 1: Medium (Smoke vs Fuel supported in both Low-Mach & Supersonic Reactive Euler)
            let show_smoke_color = tool.tracer_mode == TracerBrushMode::Smoke;
            let badge = match (is_comp, tool.tracer_mode) {
                (true, TracerBrushMode::Fuel) => "Detonation",
                (false, TracerBrushMode::Fuel) => "Combustible",
                (true, TracerBrushMode::Smoke) => "Streamlines",
                (false, TracerBrushMode::Smoke) => "Tracer",
            };
            surface_card(ui, pal, "Medium", Some(badge), |ui| {
                if let Some(mode) = segmented_pair(
                    ui,
                    pal,
                    ("Smoke", TracerBrushMode::Smoke),
                    ("Fuel", TracerBrushMode::Fuel),
                    tool.tracer_mode,
                ) {
                    actions.push(UiAction::Tool(ToolAction::SetTracerMode(mode)));
                }
                if is_comp && tool.tracer_mode == TracerBrushMode::Fuel {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "LMB paint premixed fuel · RMB spark to launch Ma 3+ detonation waves.",
                        )
                        .size(11.0)
                        .color(pal.mach),
                    );
                }
            });

            // Section 2: Smoke Color (clearly separated card from Brush parameters)
            if show_smoke_color {
                let col_badge = tool.tracer_color.display_label();
                surface_card(ui, pal, "Smoke Color", Some(&col_badge), |ui| {
                    if let Some(color) =
                        draw_smoke_color_picker(ui, pal, tool.tracer_color, time_sec)
                    {
                        actions.push(UiAction::Tool(ToolAction::SetTracerColor(color)));
                    }
                });
            }

            // Section 3: Brush parameters
            surface_card(ui, pal, "Brush", None, |ui| {
                let next_release = slider_row(
                    ui,
                    pal,
                    "Release",
                    format!("{:.2}", tool.tracer_release),
                    tool.tracer_release,
                    0.0..=2.5,
                );
                if next_release != tool.tracer_release {
                    actions.push(UiAction::Tool(ToolAction::SetTracerRelease(next_release)));
                }
                let next_radius = slider_row(
                    ui,
                    pal,
                    "Radius",
                    format!("{:.1} cm", px_to_cm(tool.tracer_radius_px)),
                    tool.tracer_radius_px,
                    6.0..=42.0,
                );
                if next_radius != tool.tracer_radius_px {
                    actions.push(UiAction::Tool(ToolAction::SetTracerRadiusPx(next_radius)));
                }
            });
        }
        ToolKind::Stir => {
            surface_card(ui, pal, "Momentum Brush", None, |ui| {
                let next_strength = slider_row(
                    ui,
                    pal,
                    "Impulse gain",
                    format!("{:.2}×", tool.stir_strength),
                    tool.stir_strength,
                    0.0..=2.0,
                );
                if next_strength != tool.stir_strength {
                    actions.push(UiAction::Tool(ToolAction::SetStirStrength(next_strength)));
                }
                let next_radius = slider_row(
                    ui,
                    pal,
                    "Radius",
                    format!("{:.1} cm", px_to_cm(tool.stir_radius_px)),
                    tool.stir_radius_px,
                    8.0..=52.0,
                );
                if next_radius != tool.stir_radius_px {
                    actions.push(UiAction::Tool(ToolAction::SetStirRadiusPx(next_radius)));
                }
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
                let next_power = slider_row(ui, pal, p_lbl, p_val, tool.temp_power, 0.0..=2.5);
                if next_power != tool.temp_power {
                    actions.push(UiAction::Tool(ToolAction::SetTempPower(next_power)));
                }
                let next_radius = slider_row(
                    ui,
                    pal,
                    "Radius",
                    format!("{:.1} cm", px_to_cm(tool.temp_radius_px)),
                    tool.temp_radius_px,
                    8.0..=48.0,
                );
                if next_radius != tool.temp_radius_px {
                    actions.push(UiAction::Tool(ToolAction::SetTempRadiusPx(next_radius)));
                }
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
                            if seg_btn(ui, pal, k.label(), tool.solid_shape == k, vec2(w3, 28.0))
                                && tool.solid_shape != k
                            {
                                actions.push(UiAction::Tool(ToolAction::SetSolidShape(k)));
                            }
                        }
                    });
                    let w2 = (ui.available_width() - 6.0) * 0.5;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        for k in [SolidShapeKind::Wedge, SolidShapeKind::Airfoil] {
                            if seg_btn(ui, pal, k.label(), tool.solid_shape == k, vec2(w2, 28.0))
                                && tool.solid_shape != k
                            {
                                actions.push(UiAction::Tool(ToolAction::SetSolidShape(k)));
                            }
                        }
                    });
                    let next_landing = slider_row(
                        ui,
                        pal,
                        "Soft landing",
                        format!("{:.0} ms", tool.solid_soft_landing_ms),
                        tool.solid_soft_landing_ms,
                        20.0..=300.0,
                    );
                    if next_landing != tool.solid_soft_landing_ms {
                        actions.push(UiAction::Tool(ToolAction::SetSolidSoftLandingMs(
                            next_landing,
                        )));
                    }
                },
            );
            if !scene.shapes.is_empty()
                && action_btn(
                    ui,
                    pal,
                    Some(Icon::Trash),
                    &format!("Clear all obstacles ({})", scene.shapes.len()),
                    vec2(ui.available_width(), 28.0),
                    true,
                )
            {
                actions.push(UiAction::ClearSolids);
            }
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
                    if seg_btn(ui, pal, "Closed", p.is_empty(), vec2(w, 28.0)) && !p.is_empty() {
                        actions.push(UiAction::Scene(SceneAction::ResetBoundaryPorts));
                    }
                    if seg_btn(ui, pal, "Wind", is_wind, vec2(w, 28.0)) && !is_wind {
                        actions.push(UiAction::Scene(SceneAction::ApplyWindTunnelBoundary));
                    }
                    if seg_btn(ui, pal, "Open", is_open, vec2(w, 28.0)) && !is_open {
                        actions.push(UiAction::Scene(SceneAction::ApplyOpenTopBoundary));
                    }
                });
            });

            surface_card(
                ui,
                pal,
                "Port Brush",
                Some(tool.boundary_brush_kind.label()),
                |ui| {
                    if let Some(kind) = segmented_pair(
                        ui,
                        pal,
                        ("Inflow", BoundaryKind::Inflow),
                        ("Outflow", BoundaryKind::Outflow),
                        tool.boundary_brush_kind,
                    ) {
                        actions.push(UiAction::Tool(ToolAction::SetBoundaryBrushKind(kind)));
                    }
                    let next_pct = slider_row(
                        ui,
                        pal,
                        "Span width",
                        format!("{:.0} cm", tool.boundary_brush_pct * domain_m),
                        tool.boundary_brush_pct,
                        5.0..=100.0,
                    );
                    if next_pct != tool.boundary_brush_pct {
                        actions.push(UiAction::Tool(ToolAction::SetBoundaryBrushPct(next_pct)));
                    }
                    if is_comp
                        && let Some(mode) = segmented_pair(
                            ui,
                            pal,
                            ("Plenum", InflowMode::TotalPressurePlenum),
                            ("Mach", InflowMode::MachFreestream),
                            tool.boundary_brush_mode,
                        )
                    {
                        actions.push(UiAction::Tool(ToolAction::SetBoundaryBrushMode(mode)));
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
                        let next_speed = slider_row(
                            ui,
                            pal,
                            lbl,
                            format_inflow_setting_explicit(
                                tool.boundary_brush_speed,
                                solver_mode,
                                tool.boundary_brush_mode,
                                domain_m,
                            ),
                            tool.boundary_brush_speed,
                            0.10..=speed_max,
                        );
                        if next_speed != tool.boundary_brush_speed {
                            actions.push(UiAction::Tool(ToolAction::SetBoundaryBrushSpeed(
                                next_speed,
                            )));
                        }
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

            // Boundary creation mode (selected boundary routes to exclusive inspector above)
        }
        ToolKind::Emitter => {
            let emitter_count = scene.emitters.len();
            draw_emitter_create_cards(ui, pal, solver_mode, tool, emitter_count, time_sec, actions);

            if emitter_count > 0
                && action_btn(
                    ui,
                    pal,
                    Some(Icon::Trash),
                    &format!("Clear all emitters ({emitter_count})"),
                    vec2(ui.available_width(), 28.0),
                    true,
                )
            {
                actions.push(UiAction::ClearEmitters);
            }
        }
    }
}
