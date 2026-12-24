use egui::{CornerRadius, Frame, Margin, RichText, Ui};

use crate::config::{PressureSolverKind, SimConfig, SolverMode};
use crate::fluid::bounds;
use crate::fluid::fields::SimStats;
use crate::scales::{FlowDiagnostics, MAX_SIM_VISCOSITY, format_nu_cm2s};
use crate::scene::SceneObjects;
use crate::ui::state::{SimAction, UiAction};
use crate::ui::theme::Palette;
use crate::ui::widgets::{label_row, segmented_pair, segmented_triple, slider_row, surface_card};

/// Project-scoped Physics & Solver inspector (saved and reset per Project).
#[allow(clippy::too_many_arguments)]
pub fn draw_physics_contents(
    ui: &mut Ui,
    pal: Palette,
    sim: &SimConfig,
    scene: &SceneObjects,
    stats: SimStats,
    project_title: &str,
    domain_m: f32,
    actions: &mut Vec<UiAction>,
) {
    let is_comp = sim.solver_mode == SolverMode::Compressible;
    ui.spacing_mut().item_spacing.y = 10.0;

    let diag = FlowDiagnostics::compute(sim, scene, stats, domain_m);
    surface_card(ui, pal, "Live Flow", Some(project_title), |ui| {
        ui.spacing_mut().item_spacing.y = 4.0;
        if is_comp {
            label_row(ui, pal, "Specific heat γ", "1.40 (Air)");
            label_row(ui, pal, "Sound speed c_0", "343 m/s");
            label_row(ui, pal, "Ambient p_∞", "101.3 kPa");
            label_row(ui, pal, "Peak Mach", &format!("{:.2} Ma", stats.max_speed));
            let clamps =
                stats.euler_rho_clamps + stats.euler_pressure_clamps + stats.euler_velocity_clamps;
            let clamps_txt = if clamps > 0.5 {
                format!(
                    "{clamps:.0} (ρ {:.0} · p/T {:.0} · u {:.0})",
                    stats.euler_rho_clamps,
                    stats.euler_pressure_clamps,
                    stats.euler_velocity_clamps
                )
            } else {
                "0".to_owned()
            };
            label_row(ui, pal, "State clamps", &clamps_txt);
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

    surface_card(ui, pal, "Project Physics", Some("Saved"), |ui| {
        let next_domain = slider_row(
            ui,
            pal,
            "Domain size L",
            format!("{domain_m:.2} m"),
            domain_m,
            0.20..=5.00,
        );
        if next_domain != domain_m {
            actions.push(UiAction::Sim(SimAction::SetDomainLength(next_domain)));
        }

        ui.add_enabled_ui(!is_comp, |ui| {
            let nu_scaled = sim.viscosity * 1000.0;
            let next_nu = slider_row(
                ui,
                pal,
                "Viscosity ν",
                format_nu_cm2s(sim.viscosity, domain_m),
                nu_scaled,
                0.0..=(MAX_SIM_VISCOSITY * 1000.0),
            );
            if (next_nu - nu_scaled).abs() > 1e-6 {
                actions.push(UiAction::Sim(SimAction::SetViscosity(
                    (next_nu / 1000.0).clamp(0.0, MAX_SIM_VISCOSITY),
                )));
            }

            let target_re_0 = diag.reynolds.unwrap_or(1200.0).clamp(15.0, 1200.0);
            let re_lbl = if sim.viscosity <= 1e-7 {
                "∞ (drag)".to_owned()
            } else {
                format!("Re {target_re_0:.0}")
            };
            let target_re = slider_row(ui, pal, "Target Re", re_lbl, target_re_0, 15.0..=1200.0);
            if (target_re - target_re_0).abs() > 0.5 {
                actions.push(UiAction::Sim(SimAction::SetViscosity(
                    diag.sim_viscosity_for_re(target_re),
                )));
            }

            let next_buoyancy = slider_row(
                ui,
                pal,
                "Buoyancy a_{ref}",
                format!("{:.2} m/s²", sim.buoyancy),
                sim.buoyancy,
                0.0..=5.0,
            );
            if next_buoyancy != sim.buoyancy {
                actions.push(UiAction::Sim(SimAction::SetBuoyancy(next_buoyancy)));
            }
            let next_relax = slider_row(
                ui,
                pal,
                "Temp relax",
                format!("{:.2} /s", sim.temp_relax),
                sim.temp_relax,
                0.0..=1.0,
            );
            if next_relax != sim.temp_relax {
                actions.push(UiAction::Sim(SimAction::SetTempRelax(next_relax)));
            }
            let next_vort = slider_row(
                ui,
                pal,
                "Vorticity ε",
                format!("{:.2}", sim.vorticity),
                sim.vorticity,
                0.0..=2.0,
            );
            if next_vort != sim.vorticity {
                actions.push(UiAction::Sim(SimAction::SetVorticity(next_vort)));
            }
        });
        if is_comp {
            Frame::NONE
                .fill(pal.mach_soft)
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(
                            "Supersonic Euler solves inviscid flow; viscosity & buoyancy apply to Low-Mach.",
                        )
                        .size(11.5)
                        .color(pal.mach),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!(
                            "State bounds: ρ {:.2}–{:.0}, p {:.3}–{:.0}, θ≤{:.0}, |u|≤{:.0}; CFL≤{:.2}.",
                            bounds::RHO_MIN,
                            bounds::RHO_MAX,
                            bounds::P_MIN,
                            bounds::P_MAX,
                            bounds::THETA_MAX,
                            bounds::VEL_MAX,
                            bounds::CFL_MAX,
                        ))
                        .size(11.0)
                        .color(pal.muted),
                    );
                    ui.label(
                        RichText::new(
                            "Non-conservative terms: radiative cooling (θ > 1.85), sponge/outflow absorption, counted state clamps.",
                        )
                        .size(11.0)
                        .color(pal.muted),
                    );
                });
        }
    });

    surface_card(ui, pal, "Solver", None, |ui| {
        label_row(ui, pal, "Regime", sim.solver_mode.label());
        if let Some(mode) = segmented_pair(
            ui,
            pal,
            ("Low-Mach", SolverMode::Incompressible),
            ("Supersonic", SolverMode::Compressible),
            sim.solver_mode,
        ) {
            actions.push(UiAction::SetSolverMode(mode));
        }

        label_row(
            ui,
            pal,
            "Velocity grid",
            &format!("{} × {}", sim.vel_grid, sim.vel_grid),
        );
        if let Some(grid) = segmented_triple(ui, pal, &[256, 512, 1024], sim.vel_grid) {
            actions.push(UiAction::Sim(SimAction::SetVelGrid(grid)));
        }

        label_row(
            ui,
            pal,
            "Tracer grid",
            &format!("{} × {}", sim.tracer_grid, sim.tracer_grid),
        );
        if let Some(grid) = segmented_triple(ui, pal, &[512, 1024, 2048], sim.tracer_grid) {
            actions.push(UiAction::Sim(SimAction::SetTracerGrid(grid)));
        }

        if !is_comp {
            label_row(ui, pal, "Pressure solve", sim.pressure_solver.label());
            if let Some(solver) = segmented_pair(
                ui,
                pal,
                ("RBGS", PressureSolverKind::Rbgs),
                ("Multigrid", PressureSolverKind::Multigrid),
                sim.pressure_solver,
            ) {
                actions.push(UiAction::Sim(SimAction::SetPressureSolver(solver)));
            }
        }
    });
}
