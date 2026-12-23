use egui::{CornerRadius, Frame, Margin, RichText, Stroke, Ui, vec2};

use crate::config::{PressureSolverKind, SimConfig, SolverMode, ToneMapKind};
use crate::fluid::fields::SimStats;
use crate::scene::SceneObjects;
use crate::ui::theme::Palette;
use crate::ui::widgets::{
    label_row, section_title, seg_btn, segmented_pair, segmented_triple, slider_row,
};
use crate::units::{FlowDiagnostics, MAX_SIM_VISCOSITY, format_nu_cm2s};

/// Modeless Tune inspector embedded directly in the right split pane (no scrim overlay).
pub fn draw_tune_contents(
    ui: &mut Ui,
    pal: Palette,
    sim: &mut SimConfig,
    scene: &SceneObjects,
    stats: SimStats,
    domain_m: f32,
) {
    let is_comp = sim.solver_mode == SolverMode::Compressible;
    ui.spacing_mut().item_spacing.y = 6.0;

    // Live dimensionless scientific readout box
    let diag = FlowDiagnostics::compute(sim, scene, stats, domain_m);
    Frame::NONE
        .fill(pal.pane_alt)
        .stroke(Stroke::new(1.0, pal.hairline))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            if is_comp {
                label_row(ui, pal, "Specific heat γ", "1.40 (Air)");
                label_row(ui, pal, "Sound speed c₀", "343 m/s");
                label_row(ui, pal, "Ambient p∞", "101.3 kPa");
                label_row(ui, pal, "Peak Mach", &format!("{:.2} Ma", stats.max_speed));
            } else {
                let re_txt = match diag.reynolds {
                    Some(re) if diag.grid_limited => format!("{re:.0} (grid-lim)"),
                    Some(re) => format!("{re:.0}"),
                    None => "Inviscid".to_owned(),
                };
                label_row(ui, pal, "Reynolds Re", &re_txt);
                label_row(
                    ui,
                    pal,
                    "Char. speed U",
                    &format!("{:.2} m/s", diag.char_u_ms),
                );
                label_row(
                    ui,
                    pal,
                    "Char. length D",
                    &format!("{:.1} cm", diag.char_d_m * 100.0),
                );
                label_row(ui, pal, "Richardson Ri", &format!("{:.2}", diag.richardson));
            }
        });

    section_title(ui, pal, "PHYSICS");
    ui.add_enabled_ui(!is_comp, |ui| {
        // Real implicit kinematic viscosity + inverse Target Re slider
        let mut nu_scaled = sim.viscosity * 1000.0;
        let old_nu = nu_scaled;
        slider_row(
            ui,
            pal,
            "Viscosity ν",
            format_nu_cm2s(sim.viscosity, domain_m),
            &mut nu_scaled,
            0.0..=(MAX_SIM_VISCOSITY * 1000.0),
        );
        if (nu_scaled - old_nu).abs() > 1e-6 {
            sim.viscosity = (nu_scaled / 1000.0).clamp(0.0, MAX_SIM_VISCOSITY);
        }

        let mut target_re = diag.reynolds.unwrap_or(1200.0).clamp(15.0, 1200.0);
        let old_re = target_re;
        let re_lbl = if sim.viscosity <= 1e-7 {
            "∞ (drag)".to_owned()
        } else {
            format!("Re {target_re:.0}")
        };
        slider_row(ui, pal, "Target Re", re_lbl, &mut target_re, 15.0..=1200.0);
        if (target_re - old_re).abs() > 0.5 {
            sim.viscosity = diag.sim_viscosity_for_re(target_re);
        }

        slider_row(
            ui,
            pal,
            "Buoyancy",
            format!("{:.1} m/s²", sim.buoyancy * 9.81),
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
            "Vorticity ε",
            format!("{:.2}", sim.vorticity),
            &mut sim.vorticity,
            0.0..=2.0,
        );
    });
    if is_comp {
        Frame::NONE
            .fill(pal.mach_soft)
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(
                        "Supersonic Euler solves inviscid compressible flow; viscosity & buoyancy apply to Low-Mach.",
                    )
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
