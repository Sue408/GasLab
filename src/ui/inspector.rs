use egui::{Align, Color32, FontFamily, Layout, RichText, Sense, vec2};

use crate::config::SolverMode;
use crate::fluid::boundary::{BoundaryKind, InflowMode};
use crate::fluid::emitter::{
    EMITTER_RADIUS_UV_MAX, EMITTER_RADIUS_UV_MIN, EmitterModMode, MAX_EMITTERS, MAX_HEAT_POWER,
    MAX_JET_POWER, MAX_MATTER_RATE, MAX_MOD_FREQ, MOD_DUTY_MAX, MOD_DUTY_MIN, MOD_FREQ_MIN,
    MatterKind, ThermalMode,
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
    surface_card(ui, pal, "Geometry", Some(shape.label()), |ui| {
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
    });

    // Rigid-body motion constraint: Fixed / Pinned (hinged rotor) / Free (2D FSI)
    let motion = shape.motion();
    surface_card(ui, pal, "Motion", Some(motion.label()), |ui| {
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
        let m_hint = match motion {
            SolidMotion::Fixed => "Stationary wall (can still be dragged manually).",
            SolidMotion::Pinned => "Hinged rotor: spins freely under aerodynamic torque.",
            SolidMotion::Free => "2D rigid body: translates, rotates & bounces under fluid forces.",
        };
        ui.label(RichText::new(m_hint).size(11.0).color(pal.muted));
        if motion != SolidMotion::Fixed {
            ui.label(
                RichText::new(format!(
                    "Limits: a ≤ {:.0} · α ≤ {:.0} · restitution {:.2} · wall margin {:.3} · damping {:.2}/{:.2}",
                    crate::fluid::rigid_body::MAX_LIN_ACCEL,
                    crate::fluid::rigid_body::MAX_ANG_ACCEL,
                    crate::fluid::rigid_body::CONTACT_RESTITUTION,
                    crate::fluid::rigid_body::WALL_MARGIN,
                    crate::fluid::rigid_body::LINEAR_DAMP_RATE,
                    crate::fluid::rigid_body::ANGULAR_DAMP_RATE,
                ))
                .size(10.5)
                .color(pal.faint),
            );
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

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let w2 = (ui.available_width() - 6.0) * 0.5;
        if action_btn(
            ui,
            pal,
            Some(Icon::Copy),
            "Duplicate",
            vec2(w2, 28.0),
            false,
        ) {
            actions.push(UiAction::DuplicateSelection);
        }
        if action_btn(ui, pal, Some(Icon::Trash), "Delete", vec2(w2, 28.0), true) {
            actions.push(UiAction::Scene(SceneAction::DeleteSolid(idx)));
        }
    });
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
    let is_sound = is_comp && tool.emitter_mod_mode == EmitterModMode::Acoustic;
    let (em_m, em_t) = (tool.emitter_matter, tool.emitter_thermal);
    let count_badge = format!("{emitter_count} / {MAX_EMITTERS}");

    // Role-based creation selector: pick what you want to place, and only its relevant controls appear.
    surface_card(ui, pal, "Emitter Type", Some(&count_badge), |ui| {
        let w3 = (ui.available_width() - 12.0) / 3.0;
        let is_smoke = !is_sound && em_m == MatterKind::Smoke;
        let is_fuel = !is_sound && em_m == MatterKind::Fuel;
        let is_fan = !is_sound && em_m == MatterKind::None && em_t == ThermalMode::Off;
        let is_igniter = !is_sound && em_m == MatterKind::None && em_t != ThermalMode::Off;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for (lbl, m, th, jet, act) in [
                ("Smoke", MatterKind::Smoke, ThermalMode::Off, 0.0, is_smoke),
                ("Fuel", MatterKind::Fuel, ThermalMode::Off, 0.65, is_fuel),
                ("Fan", MatterKind::None, ThermalMode::Off, 0.90, is_fan),
            ] {
                if seg_btn(ui, pal, lbl, act, vec2(w3, 28.0)) && !act {
                    actions.push(UiAction::Tool(ToolAction::ApplyEmitterTemplate {
                        matter: m,
                        thermal: th,
                        jet,
                        mod_mode: EmitterModMode::Continuous,
                    }));
                }
            }
        });

        let w2 = (ui.available_width() - 6.0) * 0.5;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            if seg_btn(ui, pal, "Igniter", is_igniter, vec2(w2, 28.0)) && !is_igniter {
                actions.push(UiAction::Tool(ToolAction::ApplyEmitterTemplate {
                    matter: MatterKind::None,
                    thermal: ThermalMode::Heat,
                    jet: 0.0,
                    mod_mode: EmitterModMode::Continuous,
                }));
            }
            if is_comp {
                if seg_btn(ui, pal, "Sound", is_sound, vec2(w2, 28.0)) && !is_sound {
                    actions.push(UiAction::Tool(ToolAction::ApplyEmitterTemplate {
                        matter: MatterKind::None,
                        thermal: ThermalMode::Heat,
                        jet: 0.0,
                        mod_mode: EmitterModMode::Acoustic,
                    }));
                }
            } else {
                let is_pulse_smoke = is_smoke && tool.emitter_mod_mode == EmitterModMode::Pulse;
                if seg_btn(ui, pal, "Pulse Ring", is_pulse_smoke, vec2(w2, 28.0)) && !is_pulse_smoke
                {
                    actions.push(UiAction::Tool(ToolAction::ApplyEmitterTemplate {
                        matter: MatterKind::Smoke,
                        thermal: ThermalMode::Off,
                        jet: 1.35,
                        mod_mode: EmitterModMode::Pulse,
                    }));
                }
            }
        });
    });

    // Focused parameter card showing only controls relevant to the active emitter role.
    if is_sound {
        surface_card(ui, pal, "Sound Source", Some("Acoustic"), |ui| {
            ui.label(
                RichText::new("Isentropic pressure wave (zero heating). Click canvas to place.")
                    .size(11.0)
                    .color(pal.muted),
            );
            let next_amp = slider_row(
                ui,
                pal,
                "Wave amp",
                format!("{:.2}", tool.emitter_heat_power),
                tool.emitter_heat_power,
                0.10..=MAX_HEAT_POWER,
            );
            if (next_amp - tool.emitter_heat_power).abs() > 1e-5 {
                actions.push(UiAction::Tool(ToolAction::SetEmitterHeatPower(next_amp)));
            }
            let next_freq = slider_row(
                ui,
                pal,
                "Frequency",
                format!("{:.2} Hz", tool.emitter_mod_freq),
                tool.emitter_mod_freq,
                MOD_FREQ_MIN..=MAX_MOD_FREQ,
            );
            if (next_freq - tool.emitter_mod_freq).abs() > 1e-5 {
                actions.push(UiAction::Tool(ToolAction::SetEmitterModFreq(next_freq)));
            }
            let next_phase = slider_row(
                ui,
                pal,
                "Phase",
                format!("{:.0}°", tool.emitter_mod_phase_deg),
                tool.emitter_mod_phase_deg,
                0.0..=360.0,
            );
            if (next_phase - tool.emitter_mod_phase_deg).abs() > 1e-3 {
                actions.push(UiAction::Tool(ToolAction::SetEmitterModPhaseDeg(
                    next_phase,
                )));
            }
            ui.label(
                RichText::new("Phase offset in degrees (0°–360° = 1 full wave cycle).")
                    .size(10.5)
                    .color(pal.faint),
            );
            let next_radius = slider_row(
                ui,
                pal,
                "Radius",
                format!("{:.0} px", tool.emitter_radius_px),
                tool.emitter_radius_px,
                8.0..=48.0,
            );
            if (next_radius - tool.emitter_radius_px).abs() > 1e-4 {
                actions.push(UiAction::Tool(ToolAction::SetEmitterRadiusPx(next_radius)));
            }
        });
        return;
    }

    surface_card(ui, pal, "Parameters", None, |ui| {
        if em_m == MatterKind::Smoke
            && let Some(color) = draw_smoke_color_picker(ui, pal, tool.emitter_color, time_sec)
        {
            actions.push(UiAction::Tool(ToolAction::SetEmitterColor(color)));
        }
        if em_m != MatterKind::None {
            let next_rate = slider_row(
                ui,
                pal,
                "Density",
                format!("{:.2}", tool.emitter_matter_rate),
                tool.emitter_matter_rate,
                0.10..=MAX_MATTER_RATE,
            );
            if (next_rate - tool.emitter_matter_rate).abs() > 1e-5 {
                actions.push(UiAction::Tool(ToolAction::SetEmitterMatterRate(next_rate)));
            }
        }
        if em_m == MatterKind::Fuel || em_t != ThermalMode::Off {
            let w3 = (ui.available_width() - 12.0) / 3.0;
            label_row(ui, pal, "Thermal", em_t.label());
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                for t in [ThermalMode::Off, ThermalMode::Heat, ThermalMode::Cool] {
                    if seg_btn(ui, pal, t.label(), em_t == t, vec2(w3, 26.0)) && em_t != t {
                        actions.push(UiAction::Tool(ToolAction::SetEmitterThermal(t)));
                    }
                }
            });
            if em_t != ThermalMode::Off {
                let next_power = slider_row(
                    ui,
                    pal,
                    "Thermal power",
                    format!("{:.2}", tool.emitter_heat_power),
                    tool.emitter_heat_power,
                    0.10..=MAX_HEAT_POWER,
                );
                if (next_power - tool.emitter_heat_power).abs() > 1e-5 {
                    actions.push(UiAction::Tool(ToolAction::SetEmitterHeatPower(next_power)));
                }
            }
            if is_comp && em_m == MatterKind::Fuel && em_t == ThermalMode::Cool {
                ui.label(
                    RichText::new("Check-valve cold premix for RDE / PDE refill.")
                        .size(11.0)
                        .color(pal.muted),
                );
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
        if (next_jet - tool.emitter_jet_power).abs() > 1e-5 {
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
        if (next_radius - tool.emitter_radius_px).abs() > 1e-4 {
            actions.push(UiAction::Tool(ToolAction::SetEmitterRadiusPx(next_radius)));
        }
    });

    // Trigger schedule for newly created emitters
    let trig_active = tool.emitter_mod_mode;
    surface_card(ui, pal, "Trigger", Some(trig_active.label()), |ui| {
        let w3 = (ui.available_width() - 12.0) / 3.0;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for mode in [
                EmitterModMode::Continuous,
                EmitterModMode::OneShot,
                EmitterModMode::Pulse,
            ] {
                if seg_btn(ui, pal, mode.label(), trig_active == mode, vec2(w3, 26.0))
                    && trig_active != mode
                {
                    actions.push(UiAction::Tool(ToolAction::SetEmitterModMode(mode)));
                }
            }
        });
        let hint = match trig_active {
            EmitterModMode::Continuous => "Steady output while running.",
            EmitterModMode::OneShot => "Fires once for 0.13 s after placement (RDE starter).",
            EmitterModMode::Pulse => "Periodic on/off bursts (vortex rings / PDE spark).",
            EmitterModMode::Acoustic => "",
        };
        if !hint.is_empty() {
            ui.label(RichText::new(hint).size(11.0).color(pal.muted));
        }
        if trig_active == EmitterModMode::Pulse {
            let next_freq = slider_row(
                ui,
                pal,
                "Frequency",
                format!("{:.2} Hz", tool.emitter_mod_freq),
                tool.emitter_mod_freq,
                MOD_FREQ_MIN..=MAX_MOD_FREQ,
            );
            if (next_freq - tool.emitter_mod_freq).abs() > 1e-5 {
                actions.push(UiAction::Tool(ToolAction::SetEmitterModFreq(next_freq)));
            }
            let next_duty = slider_row(
                ui,
                pal,
                "Duty cycle",
                format!("{:.0}%", tool.emitter_mod_duty * 100.0),
                tool.emitter_mod_duty,
                MOD_DUTY_MIN..=MOD_DUTY_MAX,
            );
            if (next_duty - tool.emitter_mod_duty).abs() > 1e-4 {
                actions.push(UiAction::Tool(ToolAction::SetEmitterModDuty(next_duty)));
            }
        }
    });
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
    let is_comp = solver_mode == SolverMode::Compressible;
    let Some(idx) = scene.selected_emitter_idx() else {
        return;
    };
    let em = scene.emitters[idx];
    if !em.is_active() {
        return;
    }
    let summary_base = em.summary_label();
    let expired = em.is_one_shot_expired(time_sec);
    let summary = if expired {
        format!("{summary_base} · Fired")
    } else {
        summary_base
    };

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

    let section_title = if is_comp {
        "Energy & Jet"
    } else {
        "Thermal & Jet"
    };
    surface_card(ui, pal, section_title, None, |ui| {
        let tmode = em.thermal_mode();
        let mod_mode = em.mod_mode();
        let is_sound = is_comp && mod_mode == EmitterModMode::Acoustic;
        let energy_lbl = if is_sound { "Sound" } else { tmode.label() };
        label_row(
            ui,
            pal,
            if is_comp { "Energy" } else { "Thermal" },
            energy_lbl,
        );
        if is_comp {
            let w4 = (ui.available_width() - 18.0) / 4.0;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                for t in [ThermalMode::Off, ThermalMode::Heat, ThermalMode::Cool] {
                    let active = !is_sound && tmode == t;
                    if seg_btn(ui, pal, t.label(), active, vec2(w4, 28.0)) && !active {
                        actions.push(UiAction::Scene(SceneAction::SetEmitterThermalMode {
                            idx,
                            mode: t,
                        }));
                    }
                }
                if seg_btn(ui, pal, "Sound", is_sound, vec2(w4, 28.0)) && !is_sound {
                    actions.push(UiAction::Scene(SceneAction::SetEmitterModMode {
                        idx,
                        mode: EmitterModMode::Acoustic,
                    }));
                }
            });
        } else {
            let w3 = (ui.available_width() - 12.0) / 3.0;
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
        }

        let signed_h = em.signed_heat();
        if signed_h.abs() > 1e-4 {
            let mag = signed_h.abs();
            let lbl = if is_sound {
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
        let energy_hint = if is_sound {
            Some("Isentropic pressure wave (zero heating, pure acoustics).")
        } else if em.matter() == MatterKind::Fuel && tmode == ThermalMode::Cool {
            Some("Check-valve cold premix: refills in low-p wakes & closes under shocks.")
        } else if tmode == ThermalMode::Heat {
            Some(if is_comp {
                "Hot pilot / igniter (raises temperature & pressure)."
            } else {
                "Heater / pilot flame (raises temperature & buoyancy)."
            })
        } else if tmode == ThermalMode::Cool {
            Some(if is_comp {
                "Local cooling / pressure sink."
            } else {
                "Local cooling (sinks by negative buoyancy)."
            })
        } else {
            None
        };
        if let Some(hint) = energy_hint {
            ui.label(egui::RichText::new(hint).size(11.0).color(pal.muted));
        }

        if is_sound {
            let freq = em.mod_freq();
            let next_freq = slider_row(
                ui,
                pal,
                "Frequency",
                format!("{freq:.2} Hz"),
                freq,
                MOD_FREQ_MIN..=MAX_MOD_FREQ,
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
            ui.label(
                RichText::new("Phase offset in degrees (0°–360° = 1 full cycle).")
                    .size(10.5)
                    .color(pal.faint),
            );
        } else {
            let trig_modes = [
                EmitterModMode::Continuous,
                EmitterModMode::OneShot,
                EmitterModMode::Pulse,
            ];
            let trig_active = mod_mode;
            label_row(ui, pal, "Trigger", trig_active.label());
            let w3 = (ui.available_width() - 12.0) / 3.0;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                for mode in trig_modes {
                    if seg_btn(ui, pal, mode.label(), trig_active == mode, vec2(w3, 26.0))
                        && trig_active != mode
                    {
                        actions.push(UiAction::Scene(SceneAction::SetEmitterModMode {
                            idx,
                            mode,
                        }));
                    }
                }
            });
            let trig_hint = match trig_active {
                EmitterModMode::Continuous => "Steady output while running (all active channels).",
                EmitterModMode::OneShot if expired => {
                    "Trigger window elapsed. Toggle trigger mode to re-arm."
                }
                EmitterModMode::OneShot => {
                    "Fires for 0.13 s after placement or mode change, then turns off (RDE starter)."
                }
                EmitterModMode::Pulse => {
                    "Repeats on/off bursts by Frequency & Duty (PDE / vortex rings)."
                }
                EmitterModMode::Acoustic => "",
            };
            if !trig_hint.is_empty() {
                ui.label(egui::RichText::new(trig_hint).size(11.0).color(pal.muted));
            }
            if trig_active == EmitterModMode::Pulse {
                let freq = em.mod_freq();
                let next_freq = slider_row(
                    ui,
                    pal,
                    "Frequency",
                    format!("{freq:.2} Hz"),
                    freq,
                    MOD_FREQ_MIN..=MAX_MOD_FREQ,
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
                let duty = em.mod_duty();
                let next_duty = slider_row(
                    ui,
                    pal,
                    "Duty cycle",
                    format!("{:.0}%", duty * 100.0),
                    duty,
                    MOD_DUTY_MIN..=MOD_DUTY_MAX,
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

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let w2 = (ui.available_width() - 6.0) * 0.5;
            if action_btn(
                ui,
                pal,
                Some(Icon::Copy),
                "Duplicate",
                vec2(w2, 28.0),
                false,
            ) {
                actions.push(UiAction::DuplicateSelection);
            }
            if action_btn(ui, pal, Some(Icon::Trash), "Delete", vec2(w2, 28.0), true) {
                actions.push(UiAction::Scene(SceneAction::DeleteEmitter(idx)));
            }
        });
    });
}
