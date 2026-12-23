use egui::{
    Area, Button, Context, CornerRadius, Frame, Id, Margin, Order, RichText, ScrollArea, Stroke,
    pos2, vec2,
};

use crate::config::SolverMode;
use crate::fluid::boundary::{BoundaryConfig, BoundaryKind};
use crate::fluid::emitter::{
    MAX_EMITTERS, MAX_HEAT_POWER, MAX_JET_POWER, MAX_MATTER_RATE, MatterKind, ThermalMode,
};
use crate::layout::WorkspaceLayout;
use crate::scene::{SceneObjects, Selection};
use crate::tool::{SolidShapeKind, ToolKind, ToolState, TracerBrushMode};
use crate::ui::inspector::{
    draw_selected_boundary, draw_selected_emitter, draw_selected_solid, draw_swatch_picker,
};
use crate::ui::state::UiAction;
use crate::ui::theme::Palette;
use crate::ui::widgets::{label_row, seg_btn, segmented_pair, slider_row, status_pill};
use crate::units::format_inflow_setting;

#[allow(clippy::too_many_arguments)]
pub fn draw_left_pane(
    ctx: &Context,
    layout: &WorkspaceLayout,
    solver_mode: SolverMode,
    domain_m: f32,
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

            // Flush solid background + crisp 1px right hairline divider (no floating card!)
            let header_h = 44.0;
            let header_rect =
                egui::Rect::from_min_size(rect.min, vec2(rect.width() - 1.0, header_h));
            let footer_h = 46.0;
            let footer_rect = egui::Rect::from_min_max(
                pos2(rect.min.x, rect.max.y - footer_h),
                pos2(rect.max.x - 1.0, rect.max.y),
            );
            {
                let painter = ui.painter();
                painter.rect_filled(rect, CornerRadius::ZERO, pal.pane);
                painter.rect_filled(footer_rect, CornerRadius::ZERO, pal.pane_alt);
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
            ui.scope_builder(egui::UiBuilder::new().max_rect(header_rect), |ui| {
                Frame::NONE
                    .inner_margin(Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 1.0;
                            ui.label(
                                RichText::new(tool.active.title())
                                    .size(13.0)
                                    .strong()
                                    .color(pal.text),
                            );
                            let sub = if is_comp {
                                "Supersonic · Euler"
                            } else {
                                "Low-Mach · Thermal"
                            };
                            ui.label(RichText::new(sub).size(10.5).color(pal.faint));
                        });
                    });
            });

            // Footer hint strip
            ui.scope_builder(egui::UiBuilder::new().max_rect(footer_rect), |ui| {
                Frame::NONE
                    .inner_margin(Margin::symmetric(12, 7))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(tool.active.card_hint())
                                .size(10.5)
                                .color(pal.faint),
                        );
                    });
            });

            // Scrollable body between header and footer
            let body_rect = egui::Rect::from_min_max(
                pos2(rect.min.x, rect.min.y + header_h),
                pos2(rect.max.x - 1.0, rect.max.y - footer_h),
            );
            ui.scope_builder(egui::UiBuilder::new().max_rect(body_rect), |ui| {
                Frame::NONE
                    .inner_margin(Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        ScrollArea::vertical()
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 6.0;
                                draw_tool_body(
                                    ui,
                                    pal,
                                    solver_mode,
                                    domain_m,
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
    tool: &mut ToolState,
    scene: &mut SceneObjects,
    sim_width: f32,
    actions: &mut Vec<UiAction>,
) {
    let is_comp = solver_mode == SolverMode::Compressible;
    let px_to_cm = |px: f32| (px / sim_width.max(1.0)) * domain_m * 100.0;
    match tool.active {
        ToolKind::Tracer => {
            if !is_comp {
                let mode_name = match tool.tracer_mode {
                    TracerBrushMode::Smoke => "Smoke",
                    TracerBrushMode::Fuel => "Fuel",
                };
                label_row(ui, pal, "Mode", mode_name);
                segmented_pair(
                    ui,
                    pal,
                    ("Smoke", TracerBrushMode::Smoke),
                    ("Fuel", TracerBrushMode::Fuel),
                    &mut tool.tracer_mode,
                );
            } else {
                Frame::NONE
                    .fill(pal.mach_soft)
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new("Supersonic tracer tracks streamlines (Fuel combustion is Low-Mach only).")
                                .size(10.5)
                                .color(pal.mach),
                        );
                    });
            }
            match tool.tracer_mode {
                TracerBrushMode::Smoke if !is_comp => {
                    label_row(ui, pal, "Color", tool.current_swatch().name);
                    draw_swatch_picker(ui, pal, &mut tool.tracer_swatch_idx);
                }
                TracerBrushMode::Fuel if !is_comp => {
                    ui.horizontal(|ui| {
                        let w = (ui.available_width() - 4.0) * 0.5;
                        status_pill(ui, pal, "Fuel · LMB", pal.accent, vec2(w, 24.0));
                        status_pill(ui, pal, "Ignite · RMB", pal.mach, vec2(w, 24.0));
                    });
                }
                _ => {
                    label_row(ui, pal, "Color", tool.current_swatch().name);
                    draw_swatch_picker(ui, pal, &mut tool.tracer_swatch_idx);
                }
            }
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
        }
        ToolKind::Stir => {
            slider_row(
                ui,
                pal,
                "Force",
                format!("{:.2} m/s²", tool.stir_strength * domain_m),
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
        }
        ToolKind::Temperature => {
            let (l_lbl, r_lbl) = if is_comp {
                ("Blast · LMB", "Rarefy · RMB")
            } else {
                ("Heat · LMB", "Cool · RMB")
            };
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let w = (ui.available_width() - 4.0) * 0.5;
                status_pill(ui, pal, l_lbl, pal.danger, vec2(w, 24.0));
                status_pill(ui, pal, r_lbl, pal.accent, vec2(w, 24.0));
            });
            let (p_lbl, p_val) = if is_comp {
                ("Pulse Δp", format!("+{:.0} kPa", tool.temp_power * 120.0))
            } else {
                ("Heat rate", format!("{:.0} K/s", tool.temp_power * 100.0))
            };
            slider_row(ui, pal, p_lbl, p_val, &mut tool.temp_power, 0.0..=2.5);
            slider_row(
                ui,
                pal,
                "Radius",
                format!("{:.1} cm", px_to_cm(tool.temp_radius_px)),
                &mut tool.temp_radius_px,
                8.0..=48.0,
            );
        }
        ToolKind::Solid => {
            label_row(ui, pal, "Shape", tool.solid_shape.label());
            let w3 = (ui.available_width() - 8.0) / 3.0;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for k in [
                    SolidShapeKind::Circle,
                    SolidShapeKind::Rect,
                    SolidShapeKind::Capsule,
                ] {
                    if seg_btn(ui, pal, k.label(), tool.solid_shape == k, vec2(w3, 22.0)) {
                        tool.solid_shape = k;
                    }
                }
            });
            let w2 = (ui.available_width() - 4.0) * 0.5;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for k in [SolidShapeKind::Wedge, SolidShapeKind::Airfoil] {
                    if seg_btn(ui, pal, k.label(), tool.solid_shape == k, vec2(w2, 22.0)) {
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
            draw_selected_solid(ui, pal, scene, domain_m);
        }
        ToolKind::Boundary => {
            label_row(ui, pal, "Quick layout", "");
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let w = (ui.available_width() - 8.0) / 3.0;
                let p = &scene.boundary.ports;
                let full = |i: usize, k| p[i].kind == k && p[i].b0 == 0 && p[i].b1 == 64;
                let is_wind =
                    p.len() == 2 && full(0, BoundaryKind::Inflow) && full(1, BoundaryKind::Outflow);
                let is_open = p.len() == 1 && full(0, BoundaryKind::Outflow);
                if seg_btn(ui, pal, "Closed", p.is_empty(), vec2(w, 24.0)) {
                    scene.reset_boundaries();
                }
                if seg_btn(ui, pal, "Wind", is_wind, vec2(w, 24.0)) {
                    scene.boundary = BoundaryConfig::wind_tunnel(tool.boundary_brush_speed);
                    scene.selection = Some(Selection::Boundary(0));
                }
                if seg_btn(ui, pal, "Open", is_open, vec2(w, 24.0)) {
                    scene.boundary = BoundaryConfig::open_top();
                    scene.selection = Some(Selection::Boundary(0));
                }
            });
            label_row(ui, pal, "Paint mode", tool.boundary_brush_kind.label());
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
            if scene.selected_boundary_port().is_some() {
                draw_selected_boundary(ui, pal, solver_mode, domain_m, tool, scene);
            } else {
                let lbl = if is_comp { "Inlet" } else { "Inflow" };
                slider_row(
                    ui,
                    pal,
                    lbl,
                    format_inflow_setting(tool.boundary_brush_speed, solver_mode, domain_m),
                    &mut tool.boundary_brush_speed,
                    0.10..=2.50,
                );
            }
            if scene.boundary.inflow_blocked_by_no_outflow() {
                ui.label(
                    RichText::new("Add an Outflow opening to start flow")
                        .size(10.5)
                        .color(pal.mach),
                );
            }
        }
        ToolKind::Emitter => {
            let emitter_count = scene.emitters.len();
            if scene.selected_emitter_idx().is_some() {
                draw_selected_emitter(ui, pal, scene, sim_width);
            } else {
                label_row(
                    ui,
                    pal,
                    "Quick fill",
                    &format!("{emitter_count} / {MAX_EMITTERS}"),
                );
                let (em_m, em_t) = (tool.emitter_matter, tool.emitter_thermal);
                let w4 = (ui.available_width() - 12.0) / 4.0;
                let tmpls = [
                    (
                        "Smoke",
                        MatterKind::Smoke,
                        ThermalMode::Off,
                        0.0,
                        em_m == MatterKind::Smoke && em_t == ThermalMode::Off,
                    ),
                    (
                        "Fuel",
                        MatterKind::Fuel,
                        ThermalMode::Off,
                        0.65,
                        em_m == MatterKind::Fuel && em_t == ThermalMode::Off,
                    ),
                    (
                        "Fan",
                        MatterKind::None,
                        ThermalMode::Off,
                        0.90,
                        em_m == MatterKind::None
                            && em_t == ThermalMode::Off
                            && tool.emitter_jet_power > 0.0,
                    ),
                    (
                        "Heat",
                        MatterKind::None,
                        ThermalMode::Heat,
                        0.0,
                        em_m == MatterKind::None && em_t != ThermalMode::Off,
                    ),
                ];
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    for (lbl, m, th, jet, act) in tmpls {
                        if seg_btn(ui, pal, lbl, act, vec2(w4, 22.0)) {
                            tool.apply_emitter_template(m, th, jet);
                        }
                    }
                });
                label_row(ui, pal, "Matter", tool.emitter_matter.label());
                let w3 = (ui.available_width() - 8.0) / 3.0;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    for m in [MatterKind::None, MatterKind::Smoke, MatterKind::Fuel] {
                        if seg_btn(ui, pal, m.label(), tool.emitter_matter == m, vec2(w3, 22.0)) {
                            tool.emitter_matter = m;
                        }
                    }
                });
                if tool.emitter_matter == MatterKind::Smoke {
                    draw_swatch_picker(ui, pal, &mut tool.emitter_swatch_idx);
                }
                if tool.emitter_matter != MatterKind::None {
                    slider_row(
                        ui,
                        pal,
                        "Density",
                        format!("{:.2}", tool.emitter_matter_rate),
                        &mut tool.emitter_matter_rate,
                        0.10..=MAX_MATTER_RATE,
                    );
                }
                label_row(ui, pal, "Thermal", tool.emitter_thermal.label());
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    for t in [ThermalMode::Off, ThermalMode::Heat, ThermalMode::Cool] {
                        if seg_btn(
                            ui,
                            pal,
                            t.label(),
                            tool.emitter_thermal == t,
                            vec2(w3, 22.0),
                        ) {
                            tool.emitter_thermal = t;
                        }
                    }
                });
                if tool.emitter_thermal != ThermalMode::Off {
                    slider_row(
                        ui,
                        pal,
                        "Thermal power",
                        format!("{:.2}", tool.emitter_heat_power),
                        &mut tool.emitter_heat_power,
                        0.10..=MAX_HEAT_POWER,
                    );
                }
                slider_row(
                    ui,
                    pal,
                    "Jet thrust",
                    format!("{:.2}", tool.emitter_jet_power),
                    &mut tool.emitter_jet_power,
                    0.0..=MAX_JET_POWER,
                );
                slider_row(
                    ui,
                    pal,
                    "Radius",
                    format!("{:.0} px", tool.emitter_radius_px),
                    &mut tool.emitter_radius_px,
                    8.0..=48.0,
                );
            }
            if emitter_count > 0 {
                let clear_btn = Button::new(
                    RichText::new(format!("Clear emitters ({emitter_count}) · E"))
                        .size(11.0)
                        .color(pal.danger),
                )
                .fill(pal.danger_soft)
                .stroke(Stroke::new(1.0, pal.hairline))
                .corner_radius(CornerRadius::same(4))
                .min_size(vec2(ui.available_width(), 24.0));
                if ui.add(clear_btn).clicked() {
                    actions.push(UiAction::ClearEmitters);
                }
            }
        }
    }
}
