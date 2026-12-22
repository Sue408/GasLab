use crate::config::{PressureSolverKind, SimConfig, ToneMapKind};
use crate::fluid::boundary::{BoundaryConfig, BoundaryEdge, BoundaryKind};
use crate::layout::WorkspaceLayout;
use crate::tool::{SolidShapeKind, TRACER_SWATCHES, ToolKind, ToolState};
use crate::ui::widgets::{
    icon_button, label_row, section_title, seg_btn, segmented_pair, segmented_triple, slider_row,
    status_pill,
};
use crate::ui::{UiAction, icons, theme};
use egui::{
    Align, Align2, Area, Color32, Context, CornerRadius, Frame, Id, Layout, Margin, Order,
    RichText, Sense, Stroke, pos2, vec2,
};

const CONTEXT_CARD_INSET: f32 = 12.0;

pub fn draw_context_card(
    ctx: &Context,
    layout: &WorkspaceLayout,
    tool: &mut ToolState,
    boundary: &mut BoundaryConfig,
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
                            label_row(ui, "Color", tool.current_swatch().name);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 7.0;
                                for (idx, sw) in TRACER_SWATCHES.iter().enumerate() {
                                    let c = Color32::from_rgb(sw.rgb[0], sw.rgb[1], sw.rgb[2]);
                                    let (r, resp) =
                                        ui.allocate_exact_size(vec2(18.0, 18.0), Sense::click());
                                    ui.painter().circle_filled(r.center(), 8.0, c);
                                    if idx == tool.tracer_swatch_idx {
                                        ui.painter().circle_stroke(
                                            r.center(),
                                            8.5,
                                            Stroke::new(1.8, Color32::WHITE),
                                        );
                                    }
                                    if resp.on_hover_text(sw.name).clicked() {
                                        tool.tracer_swatch_idx = idx;
                                    }
                                }
                            });
                            ui.add_space(4.0);
                            slider_row(
                                ui,
                                "Release",
                                format!("{:.2}", tool.tracer_release),
                                &mut tool.tracer_release,
                                0.0..=1.0,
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
                                0.0..=1.0,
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
                                0.0..=1.0,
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
                            let shape_name = match tool.solid_shape {
                                SolidShapeKind::Circle => "Circle",
                                SolidShapeKind::Rect => "Rect",
                            };
                            label_row(ui, "Shape", shape_name);
                            segmented_pair(
                                ui,
                                ("Circle", SolidShapeKind::Circle),
                                ("Rect", SolidShapeKind::Rect),
                                &mut tool.solid_shape,
                            );
                            ui.add_space(4.0);
                            slider_row(
                                ui,
                                "Soft landing",
                                format!("{:.0} ms", tool.solid_soft_landing_ms),
                                &mut tool.solid_soft_landing_ms,
                                20.0..=300.0,
                            );
                        }
                        ToolKind::Boundary => {
                            label_row(ui, "Quick preset", "");
                            ui.horizontal(|ui| {
                                let w = (ui.available_width() - 8.0) / 3.0;
                                let is_closed = *boundary
                                    == BoundaryConfig {
                                        inflow_speed: boundary.inflow_speed,
                                        ..BoundaryConfig::closed()
                                    };
                                let is_wind =
                                    *boundary == BoundaryConfig::wind_tunnel(boundary.inflow_speed);
                                let is_open =
                                    *boundary == BoundaryConfig::open_top(boundary.inflow_speed);
                                if seg_btn(ui, "Closed", is_closed, vec2(w, 24.0)) {
                                    *boundary = BoundaryConfig {
                                        inflow_speed: boundary.inflow_speed,
                                        ..BoundaryConfig::closed()
                                    };
                                }
                                if seg_btn(ui, "Wind", is_wind, vec2(w, 24.0)) {
                                    *boundary = BoundaryConfig::wind_tunnel(boundary.inflow_speed);
                                }
                                if seg_btn(ui, "Open", is_open, vec2(w, 24.0)) {
                                    *boundary = BoundaryConfig::open_top(boundary.inflow_speed);
                                }
                            });
                            ui.add_space(4.0);
                            for edge in BoundaryEdge::ALL {
                                ui.horizontal(|ui| {
                                    ui.set_min_height(22.0);
                                    ui.add_sized(
                                        vec2(46.0, 22.0),
                                        egui::Label::new(
                                            RichText::new(edge.label())
                                                .size(11.0)
                                                .color(theme::MUTED),
                                        ),
                                    );
                                    let btn_w = ((ui.available_width() - 8.0) / 3.0).max(32.0);
                                    let cur = boundary.get(edge);
                                    for kind in [
                                        BoundaryKind::Wall,
                                        BoundaryKind::Inflow,
                                        BoundaryKind::Outflow,
                                    ] {
                                        if seg_btn(ui, kind.label(), cur == kind, vec2(btn_w, 22.0))
                                        {
                                            boundary.set_edge(edge, kind);
                                        }
                                    }
                                });
                            }
                            ui.add_space(4.0);
                            slider_row(
                                ui,
                                "Inflow speed",
                                format!("{:.2}", boundary.inflow_speed),
                                &mut boundary.inflow_speed,
                                0.10..=2.50,
                            );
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

pub fn draw_tune_drawer(
    ctx: &Context,
    layout: &WorkspaceLayout,
    sim: &mut SimConfig,
    actions: &mut Vec<UiAction>,
) {
    let screen = egui::Rect::from_min_size(
        pos2(0.0, 0.0),
        vec2(layout.screen_pt[0], layout.screen_pt[1]),
    );
    let drawer_w = 330.0_f32.min(layout.screen_pt[0] - 24.0);
    let drawer_rect = egui::Rect::from_min_max(
        pos2(screen.max.x - drawer_w - 12.0, 12.0),
        pos2(screen.max.x - 12.0, screen.max.y - 12.0),
    );

    Area::new(Id::unique("tune_scrim"))
        .fixed_pos(screen.min)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            let resp = ui.allocate_rect(screen, Sense::click());
            ui.painter()
                .rect_filled(screen, CornerRadius::ZERO, theme::SCRIM);
            if resp.clicked() {
                actions.push(UiAction::CloseTuneDrawer);
            }
        });

    Area::new(Id::unique("tune_drawer"))
        .fixed_pos(drawer_rect.min)
        .order(Order::Tooltip)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(theme::BG_DRAWER)
                .stroke(Stroke::new(1.0, theme::LINE_STRONG))
                .corner_radius(CornerRadius::same(18))
                .inner_margin(Margin::same(16))
                .show(ui, |ui| {
                    ui.set_min_size(vec2(
                        drawer_rect.width() - 32.0,
                        drawer_rect.height() - 32.0,
                    ));
                    ui.set_max_size(vec2(
                        drawer_rect.width() - 32.0,
                        drawer_rect.height() - 32.0,
                    ));

                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new("PARAMETERS")
                                    .monospace()
                                    .size(9.0)
                                    .color(theme::FAINT),
                            );
                            ui.label(RichText::new("Tune").size(16.0).strong().color(theme::TEXT));
                        });
                        ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
                            if icon_button(ui, vec2(30.0, 30.0), 9, "Close (Esc)", |p, c, fg| {
                                icons::draw_close_icon(p, c, fg);
                            }) {
                                actions.push(UiAction::CloseTuneDrawer);
                            }
                        });
                    });

                    egui::ScrollArea::vertical().show(ui, |ui| {
                        section_title(ui, "PHYSICS");
                        slider_row(
                            ui,
                            "Buoyancy",
                            format!("{:.2}", sim.buoyancy),
                            &mut sim.buoyancy,
                            0.0..=2.0,
                        );
                        slider_row(
                            ui,
                            "Temperature relax",
                            format!("{:.2} /s", sim.temp_relax),
                            &mut sim.temp_relax,
                            0.0..=1.0,
                        );
                        slider_row(
                            ui,
                            "Vorticity",
                            format!("{:.2}", sim.vorticity),
                            &mut sim.vorticity,
                            0.0..=2.0,
                        );
                        ui.add_enabled_ui(false, |ui| {
                            slider_row(
                                ui,
                                "Viscosity [RESERVED]",
                                format!("{:.1}", sim.viscosity),
                                &mut sim.viscosity,
                                0.0..=1.0,
                            );
                        });

                        ui.add_space(10.0);
                        section_title(ui, "SOLVER");
                        label_row(
                            ui,
                            "Velocity grid",
                            &format!("{} x {}", sim.vel_grid, sim.vel_grid),
                        );
                        segmented_triple(ui, &[256, 512, 1024], &mut sim.vel_grid);

                        ui.add_space(4.0);
                        label_row(
                            ui,
                            "Tracer grid",
                            &format!("{} x {}", sim.tracer_grid, sim.tracer_grid),
                        );
                        segmented_triple(ui, &[512, 1024, 2048], &mut sim.tracer_grid);

                        ui.add_space(4.0);
                        label_row(ui, "Pressure solve", sim.pressure_solver.label());
                        segmented_pair(
                            ui,
                            ("RBGS", PressureSolverKind::Rbgs),
                            ("MG", PressureSolverKind::Multigrid),
                            &mut sim.pressure_solver,
                        );

                        ui.add_space(10.0);
                        section_title(ui, "APPEARANCE");
                        slider_row(
                            ui,
                            "2.5D refraction",
                            format!("{:.0}%", sim.refraction_pct),
                            &mut sim.refraction_pct,
                            0.0..=100.0,
                        );
                        slider_row(
                            ui,
                            "Bloom",
                            format!("{:.2}", sim.bloom),
                            &mut sim.bloom,
                            0.0..=1.0,
                        );
                        label_row(ui, "Tone mapping", sim.tone_map.label());
                        ui.horizontal(|ui| {
                            let w = (ui.available_width() - 8.0) / 3.0;
                            for mode in [ToneMapKind::Agx, ToneMapKind::Filmic, ToneMapKind::Linear]
                            {
                                let active = sim.tone_map == mode;
                                if seg_btn(ui, mode.label(), active, vec2(w, 26.0)) {
                                    sim.tone_map = mode;
                                }
                            }
                        });
                    });
                });
        });
}
