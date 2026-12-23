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
use crate::ui::widgets::{
    icon_button, label_row, seg_btn, segmented_pair, slider_row, status_pill,
};
use crate::ui::{UiAction, icons, theme};
use egui::{
    Align, Align2, Area, Button, Color32, Context, CornerRadius, Frame, Id, Layout, Margin, Order,
    RichText, Sense, Stroke, pos2, vec2,
};

const CONTEXT_CARD_INSET: f32 = 12.0;

pub fn draw_context_card(
    ctx: &Context,
    layout: &WorkspaceLayout,
    tool: &mut ToolState,
    scene: &mut SceneObjects,
    actions: &mut Vec<UiAction>,
) {
    let sim = layout.sim_viewport.to_egui();
    let pos = pos2(
        sim.min.x + CONTEXT_CARD_INSET,
        sim.max.y - CONTEXT_CARD_INSET,
    );
    if tool.context_minimized {
        Area::new(Id::unique("context_card_collapsed"))
            .fixed_pos(pos)
            .pivot(Align2::LEFT_BOTTOM)
            .order(Order::Middle)
            .show(ctx, |ui| {
                let mut expand = false;
                let resp = Frame::NONE
                    .fill(theme::BG_CARD)
                    .stroke(Stroke::new(1.0, theme::LINE_STRONG))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(tool.active.title())
                                    .size(12.0)
                                    .strong()
                                    .color(theme::TEXT),
                            );
                            if icon_button(
                                ui,
                                vec2(22.0, 20.0),
                                6,
                                "Expand tool panel (M)",
                                |p, c, fg| {
                                    icons::draw_chevron_icon(p, c, true, fg);
                                },
                            ) {
                                expand = true;
                            }
                        });
                    })
                    .response
                    .interact(Sense::click());
                if expand || resp.clicked() {
                    actions.push(UiAction::ToggleContextCard);
                }
            });
        return;
    }

    let card_w = (sim.width() - CONTEXT_CARD_INSET * 2.0).min(242.0);

    Area::new(Id::unique("context_card"))
        .fixed_pos(pos)
        .pivot(Align2::LEFT_BOTTOM)
        .order(Order::Middle)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(theme::BG_CARD)
                .stroke(Stroke::new(1.0, theme::LINE_STRONG))
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    ui.set_min_width(card_w - 28.0);
                    ui.set_max_width(card_w - 28.0);

                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new(tool.active.kicker())
                                    .monospace()
                                    .size(9.0)
                                    .color(theme::FAINT),
                            );
                            ui.label(
                                RichText::new(tool.active.title())
                                    .size(14.0)
                                    .strong()
                                    .color(theme::TEXT),
                            );
                        });
                        ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
                            if icon_button(
                                ui,
                                vec2(26.0, 26.0),
                                8,
                                "Minimize tool panel (M)",
                                |p, c, fg| icons::draw_chevron_icon(p, c, false, fg),
                            ) {
                                actions.push(UiAction::ToggleContextCard);
                            }
                        });
                    });

                    ui.add_space(6.0);
                    match tool.active {
                        ToolKind::Tracer => {
                            let mode_name = match tool.tracer_mode {
                                TracerBrushMode::Smoke => "Smoke",
                                TracerBrushMode::Fuel => "Fuel",
                            };
                            label_row(ui, "Mode", mode_name);
                            segmented_pair(
                                ui,
                                ("Smoke", TracerBrushMode::Smoke),
                                ("Fuel", TracerBrushMode::Fuel),
                                &mut tool.tracer_mode,
                            );
                            ui.add_space(4.0);
                            match tool.tracer_mode {
                                TracerBrushMode::Smoke => {
                                    label_row(ui, "Color", tool.current_swatch().name);
                                    draw_swatch_picker(ui, &mut tool.tracer_swatch_idx);
                                }
                                TracerBrushMode::Fuel => {
                                    ui.horizontal(|ui| {
                                        let w = (ui.available_width() - 6.0) * 0.5;
                                        status_pill(
                                            ui,
                                            "Fuel · LMB",
                                            Color32::from_rgb(110, 200, 255),
                                            vec2(w, 24.0),
                                        );
                                        status_pill(
                                            ui,
                                            "Ignite · RMB",
                                            Color32::from_rgb(255, 175, 68),
                                            vec2(w, 24.0),
                                        );
                                    });
                                }
                            }
                            ui.add_space(4.0);
                            slider_row(
                                ui,
                                "Release",
                                format!("{:.2}", tool.tracer_release),
                                &mut tool.tracer_release,
                                0.0..=2.5,
                            );
                            slider_row(
                                ui,
                                "Brush radius",
                                format!("{:.0} px", tool.tracer_radius_px),
                                &mut tool.tracer_radius_px,
                                6.0..=42.0,
                            );
                        }
                        ToolKind::Stir => {
                            slider_row(
                                ui,
                                "Strength",
                                format!("{:.2}", tool.stir_strength),
                                &mut tool.stir_strength,
                                0.0..=2.0,
                            );
                            slider_row(
                                ui,
                                "Brush radius",
                                format!("{:.0} px", tool.stir_radius_px),
                                &mut tool.stir_radius_px,
                                8.0..=52.0,
                            );
                        }
                        ToolKind::Temperature => {
                            label_row(ui, "Controls", "LMB / RMB");
                            ui.horizontal(|ui| {
                                let w = (ui.available_width() - 6.0) * 0.5;
                                status_pill(
                                    ui,
                                    "Heat · LMB",
                                    Color32::from_rgb(251, 113, 133),
                                    vec2(w, 24.0),
                                );
                                status_pill(
                                    ui,
                                    "Cool · RMB",
                                    Color32::from_rgb(125, 211, 252),
                                    vec2(w, 24.0),
                                );
                            });
                            ui.add_space(4.0);
                            slider_row(
                                ui,
                                "Power",
                                format!("{:.2}", tool.temp_power),
                                &mut tool.temp_power,
                                0.0..=2.5,
                            );
                            slider_row(
                                ui,
                                "Brush radius",
                                format!("{:.0} px", tool.temp_radius_px),
                                &mut tool.temp_radius_px,
                                8.0..=48.0,
                            );
                        }
                        ToolKind::Solid => {
                            label_row(ui, "Shape", tool.solid_shape.label());
                            let w3 = (ui.available_width() - 8.0) / 3.0;
                            ui.horizontal(|ui| {
                                for k in [
                                    SolidShapeKind::Circle,
                                    SolidShapeKind::Rect,
                                    SolidShapeKind::Capsule,
                                ] {
                                    if seg_btn(ui, k.label(), tool.solid_shape == k, vec2(w3, 22.0))
                                    {
                                        tool.solid_shape = k;
                                    }
                                }
                            });
                            ui.add_space(3.0);
                            let w2 = (ui.available_width() - 6.0) * 0.5;
                            ui.horizontal(|ui| {
                                for k in [SolidShapeKind::Wedge, SolidShapeKind::Airfoil] {
                                    if seg_btn(ui, k.label(), tool.solid_shape == k, vec2(w2, 22.0))
                                    {
                                        tool.solid_shape = k;
                                    }
                                }
                            });
                            ui.add_space(4.0);
                            slider_row(
                                ui,
                                "Soft landing",
                                format!("{:.0} ms", tool.solid_soft_landing_ms),
                                &mut tool.solid_soft_landing_ms,
                                20.0..=300.0,
                            );
                            draw_selected_solid(ui, scene);
                        }
                        ToolKind::Boundary => {
                            label_row(ui, "Quick preset", "");
                            ui.horizontal(|ui| {
                                let w = (ui.available_width() - 8.0) / 3.0;
                                let ports = &scene.boundary.ports;
                                let is_closed = ports.is_empty();
                                let is_wind = ports.len() == 2
                                    && ports[0].kind == BoundaryKind::Inflow
                                    && ports[0].b0 == 0
                                    && ports[0].b1 == 64
                                    && ports[1].kind == BoundaryKind::Outflow
                                    && ports[1].b0 == 0
                                    && ports[1].b1 == 64;
                                let is_open = ports.len() == 1
                                    && ports[0].kind == BoundaryKind::Outflow
                                    && ports[0].b0 == 0
                                    && ports[0].b1 == 64;
                                if seg_btn(ui, "Closed", is_closed, vec2(w, 24.0)) {
                                    scene.reset_boundaries();
                                }
                                if seg_btn(ui, "Wind", is_wind, vec2(w, 24.0)) {
                                    scene.boundary =
                                        BoundaryConfig::wind_tunnel(tool.boundary_brush_speed);
                                    scene.selection = Some(Selection::Boundary(0));
                                }
                                if seg_btn(ui, "Open", is_open, vec2(w, 24.0)) {
                                    scene.boundary = BoundaryConfig::open_top();
                                    scene.selection = Some(Selection::Boundary(0));
                                }
                            });
                            ui.add_space(4.0);
                            label_row(ui, "Paint mode", tool.boundary_brush_kind.label());
                            segmented_pair(
                                ui,
                                ("Inflow", BoundaryKind::Inflow),
                                ("Outflow", BoundaryKind::Outflow),
                                &mut tool.boundary_brush_kind,
                            );
                            ui.add_space(4.0);
                            slider_row(
                                ui,
                                "Brush width",
                                format!("{:.0}%", tool.boundary_brush_pct),
                                &mut tool.boundary_brush_pct,
                                5.0..=100.0,
                            );
                            if scene.selected_boundary_port().is_some() {
                                draw_selected_boundary(ui, tool, scene);
                            } else {
                                slider_row(
                                    ui,
                                    "Inflow speed",
                                    format!("{:.2}", tool.boundary_brush_speed),
                                    &mut tool.boundary_brush_speed,
                                    0.10..=2.50,
                                );
                            }
                            if scene.boundary.inflow_blocked_by_no_outflow() {
                                ui.add_space(2.0);
                                ui.label(
                                    RichText::new("Add an Outflow opening to start flow")
                                        .size(10.0)
                                        .color(Color32::from_rgb(246, 189, 79)),
                                );
                            }
                        }
                        ToolKind::Emitter => {
                            let emitter_count = scene.emitters.len();
                            if scene.selected_emitter_idx().is_some() {
                                draw_selected_emitter(ui, scene, sim.width());
                            } else {
                                label_row(
                                    ui,
                                    "Quick fill",
                                    &format!("{emitter_count} / {MAX_EMITTERS}"),
                                );
                                let w4 = (ui.available_width() - 12.0) / 4.0;
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    if seg_btn(
                                        ui,
                                        "Smoke",
                                        tool.emitter_matter == MatterKind::Smoke
                                            && tool.emitter_thermal == ThermalMode::Off,
                                        vec2(w4, 22.0),
                                    ) {
                                        tool.apply_emitter_template(
                                            MatterKind::Smoke,
                                            ThermalMode::Off,
                                            0.0,
                                        );
                                    }
                                    if seg_btn(
                                        ui,
                                        "Fuel",
                                        tool.emitter_matter == MatterKind::Fuel
                                            && tool.emitter_thermal == ThermalMode::Off,
                                        vec2(w4, 22.0),
                                    ) {
                                        tool.apply_emitter_template(
                                            MatterKind::Fuel,
                                            ThermalMode::Off,
                                            0.65,
                                        );
                                    }
                                    if seg_btn(
                                        ui,
                                        "Fan",
                                        tool.emitter_matter == MatterKind::None
                                            && tool.emitter_thermal == ThermalMode::Off
                                            && tool.emitter_jet_power > 0.0,
                                        vec2(w4, 22.0),
                                    ) {
                                        tool.apply_emitter_template(
                                            MatterKind::None,
                                            ThermalMode::Off,
                                            0.90,
                                        );
                                    }
                                    if seg_btn(
                                        ui,
                                        "Heat",
                                        tool.emitter_matter == MatterKind::None
                                            && tool.emitter_thermal != ThermalMode::Off,
                                        vec2(w4, 22.0),
                                    ) {
                                        tool.apply_emitter_template(
                                            MatterKind::None,
                                            ThermalMode::Heat,
                                            0.0,
                                        );
                                    }
                                });
                                ui.add_space(4.0);
                                label_row(ui, "Matter", tool.emitter_matter.label());
                                let w3 = (ui.available_width() - 8.0) / 3.0;
                                ui.horizontal(|ui| {
                                    for m in [MatterKind::None, MatterKind::Smoke, MatterKind::Fuel]
                                    {
                                        if seg_btn(
                                            ui,
                                            m.label(),
                                            tool.emitter_matter == m,
                                            vec2(w3, 22.0),
                                        ) {
                                            tool.emitter_matter = m;
                                        }
                                    }
                                });
                                if tool.emitter_matter == MatterKind::Smoke {
                                    ui.add_space(3.0);
                                    draw_swatch_picker(ui, &mut tool.emitter_swatch_idx);
                                }
                                if tool.emitter_matter != MatterKind::None {
                                    slider_row(
                                        ui,
                                        "Density",
                                        format!("{:.2}", tool.emitter_matter_rate),
                                        &mut tool.emitter_matter_rate,
                                        0.10..=MAX_MATTER_RATE,
                                    );
                                }
                                ui.add_space(3.0);
                                label_row(ui, "Thermal", tool.emitter_thermal.label());
                                ui.horizontal(|ui| {
                                    for t in
                                        [ThermalMode::Off, ThermalMode::Heat, ThermalMode::Cool]
                                    {
                                        if seg_btn(
                                            ui,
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
                                        "Thermal power",
                                        format!("{:.2}", tool.emitter_heat_power),
                                        &mut tool.emitter_heat_power,
                                        0.10..=MAX_HEAT_POWER,
                                    );
                                }
                                slider_row(
                                    ui,
                                    "Jet thrust",
                                    format!("{:.2}", tool.emitter_jet_power),
                                    &mut tool.emitter_jet_power,
                                    0.0..=MAX_JET_POWER,
                                );
                                slider_row(
                                    ui,
                                    "Radius",
                                    format!("{:.0} px", tool.emitter_radius_px),
                                    &mut tool.emitter_radius_px,
                                    8.0..=48.0,
                                );
                            }
                            if emitter_count > 0 {
                                ui.add_space(2.0);
                                let clear_btn = Button::new(
                                    RichText::new(format!("Clear emitters ({emitter_count}) · E"))
                                        .size(10.5)
                                        .color(theme::TEXT),
                                )
                                .fill(theme::BG_BUTTON)
                                .stroke(Stroke::new(1.0, theme::LINE))
                                .corner_radius(CornerRadius::same(8))
                                .min_size(vec2(ui.available_width(), 24.0));
                                if ui.add(clear_btn).clicked() {
                                    actions.push(UiAction::ClearEmitters);
                                }
                            }
                        }
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.label(
                        RichText::new(tool.active.card_hint())
                            .size(10.0)
                            .color(theme::FAINT),
                    );
                });
        });
}
