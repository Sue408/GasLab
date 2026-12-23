use egui::{CornerRadius, Frame, Margin, RichText, Ui, vec2};

use crate::config::{PressureSolverKind, SimConfig, SolverMode, ToneMapKind};
use crate::ui::theme::Palette;
use crate::ui::widgets::{
    label_row, section_title, seg_btn, segmented_pair, segmented_triple, slider_row,
};

/// Modeless Tune inspector embedded directly in the right split pane (no scrim overlay).
pub fn draw_tune_contents(ui: &mut Ui, pal: Palette, sim: &mut SimConfig) {
    let is_comp = sim.solver_mode == SolverMode::Compressible;
    ui.spacing_mut().item_spacing.y = 6.0;

    section_title(ui, pal, "PHYSICS");
    ui.add_enabled_ui(!is_comp, |ui| {
        slider_row(
            ui,
            pal,
            "Buoyancy",
            format!("{:.2}", sim.buoyancy),
            &mut sim.buoyancy,
            0.0..=2.0,
        );
        slider_row(
            ui,
            pal,
            "Temp relax",
            format!("{:.2} /s", sim.temp_relax),
            &mut sim.temp_relax,
            0.0..=1.0,
        );
        slider_row(
            ui,
            pal,
            "Vorticity",
            format!("{:.2}", sim.vorticity),
            &mut sim.vorticity,
            0.0..=2.0,
        );
    });
    ui.add_enabled_ui(false, |ui| {
        slider_row(
            ui,
            pal,
            "Viscosity [U4]",
            format!("{:.1}", sim.viscosity),
            &mut sim.viscosity,
            0.0..=1.0,
        );
    });
    if is_comp {
        Frame::NONE
            .fill(pal.mach_soft)
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.label(
                    RichText::new("Supersonic Euler mode: buoyancy & vorticity confinement apply only to Low-Mach.")
                        .size(10.5)
                        .color(pal.mach),
                );
            });
    }

    ui.add_space(6.0);
    section_title(ui, pal, "SOLVER");
    label_row(ui, pal, "Regime", sim.solver_mode.label());
    segmented_pair(
        ui,
        pal,
        ("Low-Mach", SolverMode::Incompressible),
        ("Supersonic", SolverMode::Compressible),
        &mut sim.solver_mode,
    );

    ui.add_space(2.0);
    label_row(
        ui,
        pal,
        "Velocity grid",
        &format!("{} × {}", sim.vel_grid, sim.vel_grid),
    );
    segmented_triple(ui, pal, &[256, 512, 1024], &mut sim.vel_grid);

    ui.add_space(2.0);
    label_row(
        ui,
        pal,
        "Tracer grid",
        &format!("{} × {}", sim.tracer_grid, sim.tracer_grid),
    );
    segmented_triple(ui, pal, &[512, 1024, 2048], &mut sim.tracer_grid);

    if !is_comp {
        ui.add_space(2.0);
        label_row(ui, pal, "Pressure solve", sim.pressure_solver.label());
        segmented_pair(
            ui,
            pal,
            ("RBGS", PressureSolverKind::Rbgs),
            ("Multigrid", PressureSolverKind::Multigrid),
            &mut sim.pressure_solver,
        );
    }

    ui.add_space(6.0);
    section_title(ui, pal, "APPEARANCE");
    slider_row(
        ui,
        pal,
        "2.5D refraction",
        format!("{:.0}%", sim.refraction_pct),
        &mut sim.refraction_pct,
        0.0..=100.0,
    );
    slider_row(
        ui,
        pal,
        "Bloom",
        format!("{:.2}", sim.bloom),
        &mut sim.bloom,
        0.0..=1.0,
    );
    label_row(ui, pal, "Tone mapping", sim.tone_map.label());
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let w = (ui.available_width() - 8.0) / 3.0;
        for mode in [ToneMapKind::Agx, ToneMapKind::Filmic, ToneMapKind::Linear] {
            if seg_btn(ui, pal, mode.label(), sim.tone_map == mode, vec2(w, 24.0)) {
                sim.tone_map = mode;
            }
        }
    });
}
