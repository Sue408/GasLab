use crate::config::{PressureSolverKind, SimConfig, SolverMode, ToneMapKind};
use crate::layout::WorkspaceLayout;
use crate::ui::widgets::{
    icon_button, label_row, section_title, seg_btn, segmented_pair, segmented_triple, slider_row,
};
use crate::ui::{UiAction, icons, theme};
use egui::{
    Align, Area, Context, CornerRadius, Frame, Id, Layout, Margin, Order, RichText, Sense, Stroke,
    pos2, vec2,
};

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
                        label_row(ui, "Physics engine", sim.solver_mode.label());
                        segmented_pair(
                            ui,
                            ("Incompressible", SolverMode::Incompressible),
                            ("Supersonic", SolverMode::Compressible),
                            &mut sim.solver_mode,
                        );

                        ui.add_space(4.0);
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

                        if sim.solver_mode == SolverMode::Incompressible {
                            ui.add_space(4.0);
                            label_row(ui, "Pressure solve", sim.pressure_solver.label());
                            segmented_pair(
                                ui,
                                ("RBGS", PressureSolverKind::Rbgs),
                                ("MG", PressureSolverKind::Multigrid),
                                &mut sim.pressure_solver,
                            );
                        }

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
