use egui::{Align, Color32, FontFamily, Layout, RichText, Sense, vec2};

use crate::config::SolverMode;
use crate::fluid::boundary::{BoundaryKind, InflowMode};
use crate::fluid::emitter::{
    EMITTER_RADIUS_UV_MAX, EMITTER_RADIUS_UV_MIN, EmitterModMode, MAX_EMITTERS, MAX_HEAT_POWER,
    MAX_JET_POWER, MAX_MATTER_RATE, MAX_MOD_FREQ, MatterKind, ThermalMode,
};
use crate::fluid::fields::{SimStats, srgb_to_oklab};
use crate::fluid::forces::SolidForceGpu;
use crate::fluid::solid::SolidMotion;
use crate::scales::{
    compute_aero_forces, format_force_nm, format_inflow_setting_explicit, format_torque_nmm,
};
use crate::scene::SceneObjects;
use crate::tool::{SmokeColorConfig, ToolState};
use crate::ui::color_picker::draw_smoke_color_picker;
use crate::ui::icons::Icon;
use crate::ui::state::{SceneAction, ToolAction, UiAction};
use crate::ui::theme::Palette;
use crate::ui::widgets::{action_btn, label_row, math_job, seg_btn, slider_row, surface_card};

#[allow(clippy::too_many_arguments)]
pub fn draw_selected_solid(
    ui: &mut egui::Ui,
    pal: Palette,
    scene: &SceneObjects,
    solver_mode: SolverMode,
    stats: SimStats,
    solid_force: Option<SolidForceGpu>,
    domain_m: f32,
    actions: &mut Vec<UiAction>,
) {
    let Some(idx) = scene.selected_solid_idx() else {
        return;
    };
    let shape = scene.shapes[idx];
    surface_card(ui, pal, "Selected Obstacle", Some(shape.label()), |ui| {
        if shape.is_circle() {
            let r_pct = shape.geom[2] * 100.0;
            let diam_cm = r_pct * 2.0 * domain_m;
            let next_r_pct = slider_row(
                ui,
                pal,
                "Diameter D",
                format!("{diam_cm:.1} cm"),
                r_pct,
                1.2..=45.0,
            );
            if next_r_pct != r_pct {
                actions.push(UiAction::Scene(SceneAction::SetSolidRadius {
                    idx,
                    radius: next_r_pct / 100.0,
                }));
            }
        } else {
            let w_pct = shape.geom[2] * 200.0;
            let h_pct = shape.geom[3] * 200.0;
            let next_w = slider_row(
                ui,
                pal,
                "Length",
                format!("{:.1} cm", w_pct * domain_m),
                w_pct,
                1.6..=96.0,
            );
            let next_h = slider_row(
                ui,
                pal,
                "Thickness",
                format!("{:.1} cm", h_pct * domain_m),
                h_pct,
                1.6..=96.0,
            );
            if next_w != w_pct || next_h != h_pct {
                actions.push(UiAction::Scene(SceneAction::SetSolidHalfExtents {
                    idx,
                    half_w: next_w / 200.0,
                    half_h: next_h / 200.0,
                }));
            }

            let deg = shape.angle_deg();
            let next_deg = slider_row(
                ui,
                pal,
                "Angle α",
                format!("{deg:.0}°"),
                deg,
                -180.0..=180.0,
            );
            if next_deg != deg {
                actions.push(UiAction::Scene(SceneAction::SetSolidAngleDeg {
                    idx,
                    angle_deg: next_deg,
                }));
            }
        }

        // Rigid-body motion constraint: Fixed / Pinned (hinged rotor) / Free (2D FSI)
        let motion = shape.motion();
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            let w3 = (ui.available_width() - 10.0) / 3.0;
            for m in SolidMotion::ALL {
                if seg_btn(ui, pal, m.label(), motion == m, vec2(w3, 26.0)) && motion != m {
                    actions.push(UiAction::Scene(SceneAction::SetSolidMotion {
                        idx,
                        motion: m,
                    }));
                }
            }
        });
        if motion != SolidMotion::Fixed {
            let rho_rel = shape.density_ratio();
            let next_rho = slider_row(
                ui,
                pal,
                "Density ρ_s/ρ_f",
                format!("{rho_rel:.1}×"),
                rho_rel,
                0.5..=40.0,
            );
            if (next_rho - rho_rel).abs() > 1e-3 {
                actions.push(UiAction::Scene(SceneAction::SetSolidDensity {
                    idx,
                    density_ratio: next_rho,
                }));
            }
        }

        if action_btn(
            ui,
            pal,
            Some(Icon::Trash),
            "Delete obstacle",
            vec2(ui.available_width(), 28.0),
            true,
        ) {
            actions.push(UiAction::Scene(SceneAction::DeleteSolid(idx)));
        }
    });

    if let Some(raw) = solid_force {
        let aero = compute_aero_forces(raw, solver_mode, scene, stats, domain_m);
        let badge = aero
            .l_over_d
            .map(|r| format!("L/D {r:+.2}"))
            .unwrap_or_else(|| "Static".to_owned());
        surface_card(ui, pal, "Aerodynamics", Some(&badge), |ui| {
            ui.spacing_mut().item_spacing.y = 4.0;
            force_dot_row(
                ui,
                pal,
                Color32::from_rgb(52, 211, 153),
                "Lift F_L",
                &format_force_nm(aero.lift_nm),
            );
            force_dot_row(
                ui,
                pal,
                Color32::from_rgb(248, 113, 113),
                "Drag F_D",
                &format_force_nm(aero.drag_nm),
            );
            force_dot_row(
                ui,
                pal,
                Color32::from_rgb(245, 185, 66),
                "Torque τ",
                &format_torque_nmm(aero.torque_nmm),
            );
            if let (Some(cl), Some(cd)) = (aero.cl, aero.cd) {
                label_row(ui, pal, "C_L / C_D", &format!("{cl:+.2} / {cd:+.2}"));
            }
            if shape.is_dynamic() {
                let rpm = shape.omega() * (60.0 / std::f32::consts::TAU);
                label_row(ui, pal, "Spin ω", &format!("{rpm:+.0} rpm"));
                if shape.motion() == SolidMotion::Free {
                    let v = shape.velocity();
                    let spd = (v[0] * v[0] + v[1] * v[1]).sqrt();
                    let spd_str = if solver_mode == SolverMode::Compressible {
                        format!("Ma {spd:.2}")
                    } else {
                        format!("{:.2} m/s", spd * domain_m)
                    };
                    label_row(ui, pal, "Speed |v|", &spd_str);
                }
            }
        });
    }
}

fn force_dot_row(ui: &mut egui::Ui, pal: Palette, dot: Color32, name: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let (dr, _) = ui.allocate_exact_size(vec2(7.0, 14.0), Sense::hover());
        ui.painter().circle_filled(dr.center(), 2.8, dot);
        ui.label(math_job(name, 12.0, FontFamily::Proportional, pal.muted));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new(value).monospace().size(11.5).color(pal.text));
        });
    });
}

pub fn draw_selected_boundary(
    ui: &mut egui::Ui,
    pal: Palette,
    solver_mode: SolverMode,
    domain_m: f32,
    scene: &SceneObjects,
    actions: &mut Vec<UiAction>,
) {
    let Some((idx, port)) = scene.selected_boundary_port() else {
        return;
    };
    let badge = format!("{} {}", port.edge.label(), port.kind.label());
    surface_card(ui, pal, "Selected Port", Some(&badge), |ui| {
        let pos_pct = port.center_pct();
        let width_pct = port.width_pct();
        let next_pos = slider_row(
            ui,
            pal,
            "Position",
            format!("{pos_pct:.0}%"),
            pos_pct,
            0.0..=100.0,
        );
        let next_width = slider_row(
            ui,
            pal,
            "Span width",
            format!("{width_pct:.0}%"),
            width_pct,
            5.0..=100.0,
        );
        if (next_pos - pos_pct).abs() > 0.25 || (next_width - width_pct).abs() > 0.25 {
            actions.push(UiAction::Scene(SceneAction::SetBoundarySpan {
                idx,
                pos_pct: next_pos,
                width_pct: next_width,
            }));
            return;
        }

        if port.kind == BoundaryKind::Inflow {
            if solver_mode == SolverMode::Compressible {
                let mut chosen = None;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let w = (ui.available_width() - 6.0) * 0.5;
                    if seg_btn(
                        ui,
                        pal,
                        "Total pressure",
                        port.inflow_mode == InflowMode::TotalPressurePlenum,
                        vec2(w, 26.0),
                    ) {
                        chosen = Some(InflowMode::TotalPressurePlenum);
                    }
                    if seg_btn(
                        ui,
                        pal,
                        "Mach freestream",
                        port.inflow_mode == InflowMode::MachFreestream,
                        vec2(w, 26.0),
                    ) {
                        chosen = Some(InflowMode::MachFreestream);
                    }
                });
                if let Some(mode) = chosen {
                    actions.push(UiAction::Scene(SceneAction::SetBoundaryInflowMode {
                        idx,
                        mode,
                    }));
                }
            }
            let active_mode = port.inflow_mode;
            let lbl = if solver_mode == SolverMode::Compressible {
                "Inlet"
            } else {
                "Speed"
            };
            let speed_max = if solver_mode == SolverMode::Compressible
                && active_mode == InflowMode::TotalPressurePlenum
            {
                1.15
            } else {
                2.50
            };
            let next_speed = slider_row(
                ui,
                pal,
                lbl,
                format_inflow_setting_explicit(port.speed, solver_mode, active_mode, domain_m),
                port.speed,
                0.10..=speed_max,
            );
            if next_speed != port.speed {
                actions.push(UiAction::Scene(SceneAction::SetBoundarySpeed {
                    idx,
                    speed: next_speed,
                }));
            }
        }

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let w = (ui.available_width() - 6.0) * 0.5;
            let flip_lbl = if port.kind == BoundaryKind::Inflow {
                "To Outflow"
            } else {
                "To Inflow"
            };
            if action_btn(ui, pal, None, flip_lbl, vec2(w, 30.0), false) {
                actions.push(UiAction::Scene(SceneAction::ToggleBoundaryKind(idx)));
            }
            if action_btn(ui, pal, Some(Icon::Trash), "Delete", vec2(w, 30.0), true) {
                actions.push(UiAction::Scene(SceneAction::DeleteBoundary(idx)));
            }
        });
    });
}

pub fn draw_emitter_create_cards(
    ui: &mut egui::Ui,
    pal: Palette,
    solver_mode: SolverMode,
    tool: &ToolState,
    emitter_count: usize,
    time_sec: f32,
    actions: &mut Vec<UiAction>,
) {
    let is_comp = solver_mode == SolverMode::Compressible;
    let count_badge = format!("{emitter_count} / {MAX_EMITTERS}");
    surface_card(ui, pal, "Quick Presets", Some(&count_badge), |ui| {
        let (em_m, em_t) = (tool.emitter_matter, tool.emitter_thermal);
        let w4 = (ui.available_width() - 18.0) / 4.0;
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
            ui.spacing_mut().item_spacing.x = 6.0;
            for (lbl, m, th, jet, act) in tmpls {
                if seg_btn(ui, pal, lbl, act, vec2(w4, 28.0)) {
                    actions.push(UiAction::Tool(ToolAction::ApplyEmitterTemplate {
                        matter: m,
                        thermal: th,
                        jet,
                    }));
                }
            }
        });
        if is_comp {
            ui.label(
                egui::RichText::new(
                    "Supersonic Reactive Euler: Fuel + Heat drives rocket plumes & detonations.",
                )
                .size(11.0)
                .color(pal.mach),
            );
        }
    });

    surface_card(ui, pal, "Matter", Some(tool.emitter_matter.label()), |ui| {
        let w3 = (ui.available_width() - 12.0) / 3.0;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for m in [MatterKind::None, MatterKind::Smoke, MatterKind::Fuel] {
                if seg_btn(ui, pal, m.label(), tool.emitter_matter == m, vec2(w3, 28.0))
                    && tool.emitter_matter != m
                {
                    actions.push(UiAction::Tool(ToolAction::SetEmitterMatter(m)));
                }
            }
        });
        if tool.emitter_matter == MatterKind::Smoke
            && let Some(color) = draw_smoke_color_picker(ui, pal, tool.emitter_color, time_sec)
        {
            actions.push(UiAction::Tool(ToolAction::SetEmitterColor(color)));
        }
        if tool.emitter_matter != MatterKind::None {
            let next_rate = slider_row(
                ui,
                pal,
                "Density",
                format!("{:.2}", tool.emitter_matter_rate),
                tool.emitter_matter_rate,
                0.10..=MAX_MATTER_RATE,
            );
            if next_rate != tool.emitter_matter_rate {
                actions.push(UiAction::Tool(ToolAction::SetEmitterMatterRate(next_rate)));
            }
        }
    });

    surface_card(
        ui,
        pal,
        "Thermal & Jet",
        Some(tool.emitter_thermal.label()),
        |ui| {
            let w3 = (ui.available_width() - 12.0) / 3.0;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                for t in [ThermalMode::Off, ThermalMode::Heat, ThermalMode::Cool] {
                    if seg_btn(
                        ui,
                        pal,
                        t.label(),
                        tool.emitter_thermal == t,
                        vec2(w3, 28.0),
                    ) && tool.emitter_thermal != t
                    {
                        actions.push(UiAction::Tool(ToolAction::SetEmitterThermal(t)));
                    }
                }
            });
            if tool.emitter_thermal != ThermalMode::Off {
                let next_power = slider_row(
                    ui,
                    pal,
                    "Thermal power",
                    format!("{:.2}", tool.emitter_heat_power),
                    tool.emitter_heat_power,
                    0.10..=MAX_HEAT_POWER,
                );
                if next_power != tool.emitter_heat_power {
                    actions.push(UiAction::Tool(ToolAction::SetEmitterHeatPower(next_power)));
                }
            }
            let next_jet = slider_row(
                ui,
                pal,
                "Jet thrust",
                format!("{:.2}", tool.emitter_jet_power),
                tool.emitter_jet_power,
                0.0..=MAX_JET_POWER,
            );
            if next_jet != tool.emitter_jet_power {
                actions.push(UiAction::Tool(ToolAction::SetEmitterJetPower(next_jet)));
            }
            let next_radius = slider_row(
                ui,
                pal,
                "Radius",
                format!("{:.0} px", tool.emitter_radius_px),
                tool.emitter_radius_px,
                8.0..=48.0,
            );
            if next_radius != tool.emitter_radius_px {
                actions.push(UiAction::Tool(ToolAction::SetEmitterRadiusPx(next_radius)));
            }
        },
    );
}

pub fn draw_selected_emitter(
    ui: &mut egui::Ui,
    pal: Palette,
    solver_mode: SolverMode,
    scene: &SceneObjects,
    sim_side_pt: f32,
    time_sec: f32,
    actions: &mut Vec<UiAction>,
) {
    let _ = solver_mode;
    let Some(idx) = scene.selected_emitter_idx() else {
        return;
    };
    let em = scene.emitters[idx];
    if !em.is_active() {
        return;
    }
    let summary = em.summary_label();

    surface_card(ui, pal, "Selected Emitter", Some(&summary), |ui| {
        let w3 = (ui.available_width() - 12.0) / 3.0;
        let matter = em.matter();
        label_row(ui, pal, "Matter", matter.label());
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for m in [MatterKind::None, MatterKind::Smoke, MatterKind::Fuel] {
                if seg_btn(ui, pal, m.label(), matter == m, vec2(w3, 28.0)) && matter != m {
                    actions.push(UiAction::Scene(SceneAction::SetEmitterMatter {
                        idx,
                        matter: m,
                    }));
                }
            }
        });

        if matter == MatterKind::Smoke {
            let col_cfg = SmokeColorConfig {
                rgb: em.color_rgb_u8(),
                rainbow: em.is_rainbow(),
            };
            if let Some(next) = draw_smoke_color_picker(ui, pal, col_cfg, time_sec) {
                let rgb = next.resolve_rgb_f32(time_sec);
                actions.push(UiAction::Scene(SceneAction::SetEmitterColor {
                    idx,
                    color: next,
                    oklab: srgb_to_oklab(rgb),
                }));
            }
        }

        if matter != MatterKind::None {
            let rate = em.matter_rate();
            let next_rate = slider_row(
                ui,
                pal,
                "Density",
                format!("{rate:.2}"),
                rate,
                0.05..=MAX_MATTER_RATE,
            );
            if next_rate != rate {
                actions.push(UiAction::Scene(SceneAction::SetEmitterMatterRate {
                    idx,
                    rate: next_rate,
                }));
            }
        }
    });

    surface_card(ui, pal, "Thermal & Jet", None, |ui| {
        let w3 = (ui.available_width() - 12.0) / 3.0;
        let tmode = em.thermal_mode();
        label_row(ui, pal, "Thermal", tmode.label());
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for t in [ThermalMode::Off, ThermalMode::Heat, ThermalMode::Cool] {
                if seg_btn(ui, pal, t.label(), tmode == t, vec2(w3, 28.0)) && tmode != t {
                    actions.push(UiAction::Scene(SceneAction::SetEmitterThermalMode {
                        idx,
                        mode: t,
                    }));
                }
            }
        });

        let signed_h = em.signed_heat();
        let mod_mode = em.mod_mode();
        if signed_h.abs() > 1e-4 {
            let mag = signed_h.abs();
            let lbl = if mod_mode == EmitterModMode::Acoustic {
                "Wave amp"
            } else {
                "Thermal power"
            };
            let next_mag = slider_row(
                ui,
                pal,
                lbl,
                format!("{mag:.2}"),
                mag,
                0.10..=MAX_HEAT_POWER,
            );
            if (next_mag - mag).abs() > 1e-6 {
                actions.push(UiAction::Scene(SceneAction::SetEmitterSignedHeat {
                    idx,
                    signed_heat: next_mag * signed_h.signum(),
                }));
            }
        }
        if em.matter() == MatterKind::Fuel && tmode == ThermalMode::Cool {
            ui.label(
                egui::RichText::new("Check-valve cold premix: refills in low-p wakes.")
                    .size(11.0)
                    .color(pal.muted),
            );
        }

        label_row(ui, pal, "Waveform", mod_mode.label());
        let w4 = (ui.available_width() - 18.0) / 4.0;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for mode in EmitterModMode::ALL {
                if seg_btn(ui, pal, mode.label(), mod_mode == mode, vec2(w4, 26.0))
                    && mod_mode != mode
                {
                    actions.push(UiAction::Scene(SceneAction::SetEmitterModMode {
                        idx,
                        mode,
                    }));
                }
            }
        });
        if matches!(mod_mode, EmitterModMode::Pulse | EmitterModMode::Acoustic) {
            let freq = em.mod_freq();
            let next_freq = slider_row(
                ui,
                pal,
                "Frequency",
                format!("{freq:.2} Hz"),
                freq,
                0.20..=MAX_MOD_FREQ,
            );
            if (next_freq - freq).abs() > 1e-5 {
                actions.push(UiAction::Scene(SceneAction::SetEmitterModFreq {
                    idx,
                    freq: next_freq,
                }));
            }
            let phase_deg = em.mod_phase_deg();
            let next_phase = slider_row(
                ui,
                pal,
                "Phase",
                format!("{phase_deg:.0}°"),
                phase_deg,
                0.0..=360.0,
            );
            if (next_phase - phase_deg).abs() > 1e-3 {
                actions.push(UiAction::Scene(SceneAction::SetEmitterModPhaseDeg {
                    idx,
                    phase_deg: next_phase,
                }));
            }
            if mod_mode == EmitterModMode::Pulse {
                let duty = em.mod_duty();
                let next_duty = slider_row(
                    ui,
                    pal,
                    "Duty cycle",
                    format!("{:.0}%", duty * 100.0),
                    duty,
                    0.10..=0.85,
                );
                if (next_duty - duty).abs() > 1e-4 {
                    actions.push(UiAction::Scene(SceneAction::SetEmitterModDuty {
                        idx,
                        duty: next_duty,
                    }));
                }
            }
        }

        let jet = em.jet_power();
        let next_jet = slider_row(
            ui,
            pal,
            "Jet thrust",
            format!("{jet:.2}"),
            jet,
            0.0..=MAX_JET_POWER,
        );
        if next_jet != jet {
            actions.push(UiAction::Scene(SceneAction::SetEmitterJetPower {
                idx,
                jet: next_jet,
            }));
        }
        if em.is_directional() {
            let deg = em.angle_deg();
            let next_deg = slider_row(ui, pal, "Angle", format!("{deg:.0}°"), deg, 0.0..=360.0);
            if next_deg != deg {
                actions.push(UiAction::Scene(SceneAction::SetEmitterAngleDeg {
                    idx,
                    angle_deg: next_deg,
                }));
            }
        }

        let side = sim_side_pt.max(1.0);
        let r_uv = em.radius_uv();
        let next_r_uv = slider_row(
            ui,
            pal,
            "Radius",
            format!("{:.0} px", r_uv * side),
            r_uv,
            EMITTER_RADIUS_UV_MIN..=EMITTER_RADIUS_UV_MAX,
        );
        if (next_r_uv - r_uv).abs() > 1e-6 {
            actions.push(UiAction::Scene(SceneAction::SetEmitterRadiusUv {
                idx,
                radius_uv: next_r_uv,
            }));
        }

        if action_btn(
            ui,
            pal,
            Some(Icon::Trash),
            "Delete emitter",
            vec2(ui.available_width(), 30.0),
            true,
        ) {
            actions.push(UiAction::Scene(SceneAction::DeleteEmitter(idx)));
        }
    });
}
