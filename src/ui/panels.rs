use crate::config::{PressureSolverKind, SimConfig, ToneMapKind};
use crate::layout::WorkspaceLayout;
use crate::tool::{SolidShapeKind, TRACER_SWATCHES, ToolKind, ToolState};
use crate::ui::{UiAction, theme};
use egui::{
    Align, Align2, Area, Button, Color32, Context, CornerRadius, Frame, Id, Layout, Margin, Order,
    RichText, Sense, Slider, Stroke, Ui, Vec2, pos2, vec2,
};

pub fn draw_context_card(
    ctx: &Context,
    layout: &WorkspaceLayout,
    tool: &mut ToolState,
    actions: &mut Vec<UiAction>,
) {
    let sim = layout.sim_viewport.to_egui();
    if tool.context_minimized {
        let pos = pos2(sim.min.x + 16.0, sim.max.y - 14.0);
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
                            let btn = Button::new(RichText::new("^").monospace().size(11.0))
                                .min_size(vec2(22.0, 20.0))
                                .corner_radius(CornerRadius::same(6));
                            if ui.add(btn).on_hover_text("Expand tool panel (M)").clicked() {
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

    let card_w = (sim.width() - 32.0).min(242.0);
    let pos = pos2(sim.min.x + 16.0, sim.max.y - 52.0);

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
                            let min_btn = Button::new(RichText::new("v").monospace().size(11.0))
                                .min_size(vec2(26.0, 26.0))
                                .corner_radius(CornerRadius::same(8));
                            if ui
                                .add(min_btn)
                                .on_hover_text("Minimize tool panel (M)")
                                .clicked()
                            {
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
                            let close = Button::new(RichText::new("X").monospace().size(12.0))
                                .min_size(vec2(30.0, 30.0))
                                .corner_radius(CornerRadius::same(9));
                            if ui.add(close).clicked() {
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
                        ui.horizontal(|ui| {
                            let w = (ui.available_width() - 4.0) * 0.5;
                            if seg_btn(
                                ui,
                                "RBGS",
                                sim.pressure_solver == PressureSolverKind::Rbgs,
                                vec2(w, 26.0),
                            ) {
                                sim.pressure_solver = PressureSolverKind::Rbgs;
                            }
                            ui.add_enabled_ui(false, |ui| {
                                let _ = seg_btn(ui, "MG [M4]", false, vec2(w, 26.0));
                            });
                        });

                        ui.add_space(10.0);
                        section_title(ui, "APPEARANCE");
                        slider_row(
                            ui,
                            "2.5D refraction",
                            format!("{:.0}%", sim.refraction_pct),
                            &mut sim.refraction_pct,
                            0.0..=100.0,
                        );
                        ui.add_enabled_ui(false, |ui| {
                            slider_row(
                                ui,
                                "Bloom [M4]",
                                format!("{:.2}", sim.bloom),
                                &mut sim.bloom,
                                0.0..=1.0,
                            );
                        });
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

fn section_title(ui: &mut Ui, title: &str) {
    ui.add_space(4.0);
    ui.label(
        RichText::new(title)
            .monospace()
            .size(9.5)
            .color(theme::FAINT),
    );
    ui.separator();
}

fn label_row(ui: &mut Ui, name: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(name).size(11.0).color(theme::MUTED));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(value)
                    .monospace()
                    .size(10.5)
                    .color(theme::TEXT),
            );
        });
    });
}

fn slider_row(
    ui: &mut Ui,
    name: &str,
    value_label: String,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
) {
    label_row(ui, name, &value_label);
    let width = ui.available_width();
    ui.spacing_mut().slider_width = width;
    ui.add(Slider::new(value, range).show_value(false));
}

fn segmented_pair<T: Copy + PartialEq>(
    ui: &mut Ui,
    left: (&str, T),
    right: (&str, T),
    current: &mut T,
) {
    ui.horizontal(|ui| {
        let w = (ui.available_width() - 4.0) * 0.5;
        if seg_btn(ui, left.0, *current == left.1, vec2(w, 26.0)) {
            *current = left.1;
        }
        if seg_btn(ui, right.0, *current == right.1, vec2(w, 26.0)) {
            *current = right.1;
        }
    });
}

fn segmented_triple(ui: &mut Ui, choices: &[u32; 3], current: &mut u32) {
    ui.horizontal(|ui| {
        let w = (ui.available_width() - 8.0) / 3.0;
        for &val in choices {
            if seg_btn(ui, &val.to_string(), *current == val, vec2(w, 26.0)) {
                *current = val;
            }
        }
    });
}

fn seg_btn(ui: &mut Ui, label: &str, active: bool, size: Vec2) -> bool {
    let btn = Button::new(
        RichText::new(label)
            .monospace()
            .size(10.5)
            .color(if active { theme::TEXT } else { theme::MUTED }),
    )
    .fill(if active {
        theme::BG_BUTTON_ACTIVE
    } else {
        theme::BG_SEGMENT
    })
    .stroke(Stroke::new(
        1.0,
        if active {
            theme::LINE_STRONG
        } else {
            theme::LINE
        },
    ))
    .corner_radius(CornerRadius::same(7))
    .min_size(size);
    ui.add(btn).clicked()
}

fn status_pill(ui: &mut Ui, label: &str, tint: Color32, size: Vec2) {
    let pill = Button::new(RichText::new(label).monospace().size(10.0).color(tint))
        .fill(theme::BG_SEGMENT)
        .stroke(Stroke::new(1.0, theme::LINE))
        .corner_radius(CornerRadius::same(7))
        .min_size(size)
        .sense(Sense::hover());
    ui.add(pill);
}
