use egui::{CornerRadius, Frame, Margin, RichText, Ui, vec2};

use crate::config::{PressureSolverKind, SimConfig, SolverMode, ToneMapKind};
use crate::fluid::fields::SimStats;
use crate::scales::{FlowDiagnostics, MAX_SIM_VISCOSITY, format_nu_cm2s};
use crate::scene::SceneObjects;
use crate::ui::state::{ChamberOpticalMode, ColorScheme, UiAction, UiState};
use crate::ui::theme::Palette;
use crate::ui::widgets::{
    label_row, seg_btn, segmented_pair, segmented_triple, slider_row, surface_card,
};

/// Project-scoped Physics & Solver inspector (saved and reset per Project).
#[allow(clippy::too_many_arguments)]
pub fn draw_physics_contents(
    ui: &mut Ui,
    pal: Palette,
    sim: &mut SimConfig,
    scene: &SceneObjects,
    stats: SimStats,
    project_title: &str,
    domain_m: &mut f32,
) {
    let is_comp = sim.solver_mode == SolverMode::Compressible;
    ui.spacing_mut().item_spacing.y = 10.0;

    let diag = FlowDiagnostics::compute(sim, scene, stats, *domain_m);
    surface_card(ui, pal, "Live Flow", Some(project_title), |ui| {
        ui.spacing_mut().item_spacing.y = 4.0;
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

    surface_card(ui, pal, "Project Physics", Some("Saved"), |ui| {
        slider_row(
            ui,
            pal,
            "Domain size L",
            format!("{:.2} m", *domain_m),
            domain_m,
            0.20..=5.00,
        );

        ui.add_enabled_ui(!is_comp, |ui| {
            let mut nu_scaled = sim.viscosity * 1000.0;
            let old_nu = nu_scaled;
            slider_row(
                ui,
                pal,
                "Viscosity ν",
                format_nu_cm2s(sim.viscosity, *domain_m),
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
                "Buoyancy a_ref",
                format!("{:.2} m/s²", sim.buoyancy),
                &mut sim.buoyancy,
                0.0..=5.0,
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
                });
        }
    });

    surface_card(ui, pal, "Solver", None, |ui| {
        label_row(ui, pal, "Regime", sim.solver_mode.label());
        segmented_pair(
            ui,
            pal,
            ("Low-Mach", SolverMode::Incompressible),
            ("Supersonic", SolverMode::Compressible),
            &mut sim.solver_mode,
        );

        label_row(
            ui,
            pal,
            "Velocity grid",
            &format!("{} × {}", sim.vel_grid, sim.vel_grid),
        );
        segmented_triple(ui, pal, &[256, 512, 1024], &mut sim.vel_grid);

        label_row(
            ui,
            pal,
            "Tracer grid",
            &format!("{} × {}", sim.tracer_grid, sim.tracer_grid),
        );
        segmented_triple(ui, pal, &[512, 1024, 2048], &mut sim.tracer_grid);

        if !is_comp {
            label_row(ui, pal, "Pressure solve", sim.pressure_solver.label());
            segmented_pair(
                ui,
                pal,
                ("RBGS", PressureSolverKind::Rbgs),
                ("Multigrid", PressureSolverKind::Multigrid),
                &mut sim.pressure_solver,
            );
        }
    });
}

/// Global Workspace Display & Rendering inspector (independent of project physics).
pub fn draw_display_contents(
    ui: &mut Ui,
    pal: Palette,
    sim: &mut SimConfig,
    ui_state: &UiState,
    actions: &mut Vec<UiAction>,
) {
    ui.spacing_mut().item_spacing.y = 10.0;

    surface_card(
        ui,
        pal,
        "Workspace Theme",
        Some(ui_state.color_scheme.label()),
        |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let w3 = (ui.available_width() - 12.0) / 3.0;
                for scheme in ColorScheme::ALL {
                    if seg_btn(
                        ui,
                        pal,
                        scheme.label(),
                        ui_state.color_scheme == scheme,
                        vec2(w3, 30.0),
                    ) {
                        actions.push(UiAction::SetColorScheme(scheme));
                    }
                }
            });
        },
    );

    surface_card(
        ui,
        pal,
        "Canvas Optics",
        Some(ui_state.chamber_mode.label()),
        |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let w2 = (ui.available_width() - 6.0) * 0.5;
                for mode in [ChamberOpticalMode::Darkroom, ChamberOpticalMode::Daylight] {
                    if seg_btn(
                        ui,
                        pal,
                        mode.label(),
                        ui_state.chamber_mode == mode,
                        vec2(w2, 30.0),
                    ) {
                        actions.push(UiAction::SetChamberMode(mode));
                    }
                }
            });
            let note = match ui_state.chamber_mode {
                ChamberOpticalMode::Darkroom => {
                    "Emissive HDR chamber suited for glow, flames, and high-contrast fields."
                }
                ChamberOpticalMode::Daylight => {
                    "Paper ink transmittance and silver wind-tunnel Schlieren optics."
                }
            };
            ui.label(RichText::new(note).size(11.5).color(pal.muted));
        },
    );

    surface_card(ui, pal, "Rendering", None, |ui| {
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
            ui.spacing_mut().item_spacing.x = 6.0;
            let w3 = (ui.available_width() - 12.0) / 3.0;
            for mode in [ToneMapKind::Agx, ToneMapKind::Filmic, ToneMapKind::Linear] {
                if seg_btn(ui, pal, mode.label(), sim.tone_map == mode, vec2(w3, 30.0)) {
                    sim.tone_map = mode;
                }
            }
        });
    });

    let active = u32::from(sim.approx_tracer_single_pass)
        + u32::from(sim.approx_tracer_once_per_frame)
        + u32::from(sim.approx_hdr_half_res)
        + u32::from(sim.approx_visual_f16);
    let badge = if active == 0 {
        "All off".to_owned()
    } else {
        format!("{active} active")
    };
    surface_card(ui, pal, "Approximation", Some(&badge), |ui| {
        approx_toggle(
            ui,
            pal,
            "Single-pass tracer",
            "Replaces 3-pass BFECC smoke advection with one visual pass.",
            &mut sim.approx_tracer_single_pass,
            true,
        );
        approx_toggle(
            ui,
            pal,
            "Tracer once per frame",
            "Updates visual smoke only on the final substep of a frame.",
            &mut sim.approx_tracer_once_per_frame,
            true,
        );
        approx_toggle(
            ui,
            pal,
            "Half-res HDR bloom",
            "Renders HDR/bloom at half resolution and upsamples for display.",
            &mut sim.approx_hdr_half_res,
            true,
        );
        let f16_desc = if ui_state.f16_available {
            "Stores the passive visual smoke tracer in f16 buffers."
        } else {
            "Unavailable: device does not support shader-f16 storage."
        };
        approx_toggle(
            ui,
            pal,
            "f16 scalar storage",
            f16_desc,
            &mut sim.approx_visual_f16,
            ui_state.f16_available,
        );
        ui.label(
            RichText::new("Visual only. Physics grid, timing, and default accuracy are unchanged.")
                .size(11.0)
                .color(pal.faint),
        );
    });
}

fn approx_toggle(
    ui: &mut Ui,
    pal: Palette,
    label: &str,
    description: &str,
    value: &mut bool,
    enabled: bool,
) {
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.label(RichText::new(label).size(12.0).color(pal.text));
            ui.label(RichText::new(description).size(10.5).color(pal.faint));
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if enabled {
                let label = if *value { "On" } else { "Off" };
                if seg_btn(ui, pal, label, *value, vec2(52.0, 24.0)) {
                    *value = !*value;
                }
            } else {
                ui.label(RichText::new("Unavailable").size(11.0).color(pal.faint));
            }
        });
    });
}
