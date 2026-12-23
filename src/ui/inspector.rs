use egui::vec2;

use crate::config::SolverMode;
use crate::fluid::boundary::{BoundaryKind, InflowMode};
use crate::fluid::emitter::{
    EMITTER_RADIUS_UV_MAX, EMITTER_RADIUS_UV_MIN, MAX_EMITTERS, MAX_HEAT_POWER, MAX_JET_POWER,
    MAX_MATTER_RATE, MatterKind, ThermalMode,
};
use crate::fluid::fields::srgb_to_oklab;
use crate::scales::format_inflow_setting_explicit;
use crate::scene::{SceneObjects, Selection};
use crate::tool::{SmokeColorConfig, ToolState, rgb_u8_to_f32};
use crate::ui::color_picker::draw_smoke_color_picker;
use crate::ui::icons::Icon;
use crate::ui::theme::Palette;
use crate::ui::widgets::{action_btn, label_row, seg_btn, slider_row, surface_card};

pub fn draw_selected_solid(
    ui: &mut egui::Ui,
    pal: Palette,
    scene: &mut SceneObjects,
    domain_m: f32,
) {
    let Some(idx) = scene.selected_solid_idx() else {
        return;
    };
    let shape = scene.shapes[idx];
    surface_card(ui, pal, "Selected Obstacle", Some(shape.label()), |ui| {
        if shape.is_circle() {
            let mut r_pct = shape.geom[2] * 100.0;
            let diam_cm = r_pct * 2.0 * domain_m;
            slider_row(
                ui,
                pal,
                "Diameter D",
                format!("{diam_cm:.1} cm"),
                &mut r_pct,
                1.2..=45.0,
            );
            scene.shapes[idx].set_radius(r_pct / 100.0);
        } else {
            let mut w_pct = shape.geom[2] * 200.0;
            let mut h_pct = shape.geom[3] * 200.0;
            slider_row(
                ui,
                pal,
                "Length",
                format!("{:.1} cm", w_pct * domain_m),
                &mut w_pct,
                1.6..=96.0,
            );
            slider_row(
                ui,
                pal,
                "Thickness",
                format!("{:.1} cm", h_pct * domain_m),
                &mut h_pct,
                1.6..=96.0,
            );
            scene.shapes[idx].set_half_extents(w_pct / 200.0, h_pct / 200.0);

            let mut deg = shape.angle_deg();
            slider_row(
                ui,
                pal,
                "Angle α",
                format!("{deg:.0}°"),
                &mut deg,
                -180.0..=180.0,
            );
            scene.shapes[idx].set_angle_deg(deg);
        }

        if action_btn(
            ui,
            pal,
            Some(Icon::Trash),
            "Delete obstacle",
            vec2(ui.available_width(), 30.0),
            true,
        ) {
            scene.remove_solid(idx);
        }
    });
}

pub fn draw_selected_boundary(
    ui: &mut egui::Ui,
    pal: Palette,
    solver_mode: SolverMode,
    domain_m: f32,
    tool: &mut ToolState,
    scene: &mut SceneObjects,
) {
    let Some((idx, port)) = scene.selected_boundary_port() else {
        return;
    };
    let badge = format!("{} {}", port.edge.label(), port.kind.label());
    surface_card(ui, pal, "Selected Port", Some(&badge), |ui| {
        let mut pos_pct = port.center_pct();
        let mut width_pct = port.width_pct();
        let old_pos = pos_pct;
        let old_width = width_pct;
        slider_row(
            ui,
            pal,
            "Position",
            format!("{pos_pct:.0}%"),
            &mut pos_pct,
            0.0..=100.0,
        );
        slider_row(
            ui,
            pal,
            "Span width",
            format!("{width_pct:.0}%"),
            &mut width_pct,
            5.0..=100.0,
        );
        if (pos_pct - old_pos).abs() > 0.25 || (width_pct - old_width).abs() > 0.25 {
            let next = scene.boundary.update_port_span(idx, pos_pct, width_pct);
            scene.selection = next.map(Selection::Boundary);
            return;
        }

        if port.kind == BoundaryKind::Inflow {
            if solver_mode == SolverMode::Compressible {
                let mut mode = port.inflow_mode;
                let old_mode = mode;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let w = (ui.available_width() - 6.0) * 0.5;
                    if seg_btn(
                        ui,
                        pal,
                        "Total pressure",
                        mode == InflowMode::TotalPressurePlenum,
                        vec2(w, 26.0),
                    ) {
                        mode = InflowMode::TotalPressurePlenum;
                    }
                    if seg_btn(
                        ui,
                        pal,
                        "Mach freestream",
                        mode == InflowMode::MachFreestream,
                        vec2(w, 26.0),
                    ) {
                        mode = InflowMode::MachFreestream;
                    }
                });
                if mode != old_mode {
                    scene.boundary.set_port_inflow_mode(idx, mode);
                }
            }
            let active_mode = scene.boundary.ports[idx].inflow_mode;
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
            let mut spd = scene.boundary.ports[idx].speed;
            slider_row(
                ui,
                pal,
                lbl,
                format_inflow_setting_explicit(spd, solver_mode, active_mode, domain_m),
                &mut spd,
                0.10..=speed_max,
            );
            scene.boundary.set_port_speed(idx, spd);
            tool.boundary_brush_speed = spd;
            tool.boundary_brush_mode = active_mode;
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
                let next = scene
                    .boundary
                    .toggle_port_kind(idx, tool.boundary_brush_speed);
                scene.selection = next.map(Selection::Boundary);
            }
            if action_btn(ui, pal, Some(Icon::Trash), "Delete", vec2(w, 30.0), true) {
                scene.remove_boundary(idx);
            }
        });
    });
}

pub fn draw_emitter_create_cards(
    ui: &mut egui::Ui,
    pal: Palette,
    solver_mode: SolverMode,
    tool: &mut ToolState,
    emitter_count: usize,
    time_sec: f32,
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
                let enabled = !(is_comp && m == MatterKind::Fuel);
                ui.add_enabled_ui(enabled, |ui| {
                    if seg_btn(ui, pal, lbl, act, vec2(w4, 28.0)) {
                        tool.apply_emitter_template(m, th, jet);
                    }
                })
                .response
                .on_disabled_hover_text("Fuel combustion is available in Low-Mach mode only");
            }
        });
        if is_comp {
            ui.label(
                egui::RichText::new("Supersonic mode: smoke, thermal and jet channels only.")
                    .size(11.5)
                    .color(pal.mach),
            );
        }
    });

    surface_card(ui, pal, "Matter", Some(tool.emitter_matter.label()), |ui| {
        let w3 = (ui.available_width() - 12.0) / 3.0;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for m in [MatterKind::None, MatterKind::Smoke, MatterKind::Fuel] {
                let enabled = !(is_comp && m == MatterKind::Fuel);
                ui.add_enabled_ui(enabled, |ui| {
                    if seg_btn(ui, pal, m.label(), tool.emitter_matter == m, vec2(w3, 28.0)) {
                        tool.emitter_matter = m;
                    }
                })
                .response
                .on_disabled_hover_text("Fuel combustion is available in Low-Mach mode only");
            }
        });
        if tool.emitter_matter == MatterKind::Smoke {
            draw_smoke_color_picker(ui, pal, &mut tool.emitter_color, time_sec);
        }
        if tool.emitter_matter != MatterKind::None {
            slider_row(
                ui,
                pal,
                "Density",
                format!("{:.2}", tool.emitter_matter_rate),
                &mut tool.emitter_matter_rate,
                0.10..=MAX_MATTER_RATE,
            );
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
                    ) {
                        tool.emitter_thermal = t;
                    }
                }
            });
            if tool.emitter_thermal != ThermalMode::Off {
                slider_row(
                    ui,
                    pal,
                    "Thermal power",
                    format!("{:.2}", tool.emitter_heat_power),
                    &mut tool.emitter_heat_power,
                    0.10..=MAX_HEAT_POWER,
                );
            }
            slider_row(
                ui,
                pal,
                "Jet thrust",
                format!("{:.2}", tool.emitter_jet_power),
                &mut tool.emitter_jet_power,
                0.0..=MAX_JET_POWER,
            );
            slider_row(
                ui,
                pal,
                "Radius",
                format!("{:.0} px", tool.emitter_radius_px),
                &mut tool.emitter_radius_px,
                8.0..=48.0,
            );
        },
    );
}

pub fn draw_selected_emitter(
    ui: &mut egui::Ui,
    pal: Palette,
    solver_mode: SolverMode,
    scene: &mut SceneObjects,
    sim_side_pt: f32,
    time_sec: f32,
) {
    let is_comp = solver_mode == SolverMode::Compressible;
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
                let enabled = !(is_comp && m == MatterKind::Fuel);
                ui.add_enabled_ui(enabled, |ui| {
                    if seg_btn(ui, pal, m.label(), matter == m, vec2(w3, 28.0)) {
                        scene.emitters[idx].set_matter(m, 0.80);
                    }
                })
                .response
                .on_disabled_hover_text("Fuel combustion is available in Low-Mach mode only");
            }
        });

        if matter == MatterKind::Smoke {
            let mut col_cfg = SmokeColorConfig {
                rgb: scene.emitters[idx].color_rgb_u8(),
                rainbow: scene.emitters[idx].is_rainbow(),
            };
            if draw_smoke_color_picker(ui, pal, &mut col_cfg, time_sec) {
                scene.emitters[idx].set_rainbow(col_cfg.rainbow);
                let rgb = if col_cfg.rainbow {
                    col_cfg.resolve_rgb_f32(time_sec)
                } else {
                    rgb_u8_to_f32(col_cfg.rgb)
                };
                scene.emitters[idx].set_color_oklab(srgb_to_oklab(rgb));
            }
        }

        if matter != MatterKind::None {
            let mut rate = scene.emitters[idx].matter_rate();
            slider_row(
                ui,
                pal,
                "Density",
                format!("{rate:.2}"),
                &mut rate,
                0.05..=MAX_MATTER_RATE,
            );
            scene.emitters[idx].set_matter_rate(rate);
        }
    });

    surface_card(ui, pal, "Thermal & Jet", None, |ui| {
        let w3 = (ui.available_width() - 12.0) / 3.0;
        let tmode = scene.emitters[idx].thermal_mode();
        label_row(ui, pal, "Thermal", tmode.label());
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for t in [ThermalMode::Off, ThermalMode::Heat, ThermalMode::Cool] {
                if seg_btn(ui, pal, t.label(), tmode == t, vec2(w3, 28.0)) {
                    let cur_mag = scene.emitters[idx].signed_heat().abs().max(1.0);
                    let next = match t {
                        ThermalMode::Off => 0.0,
                        ThermalMode::Heat => cur_mag,
                        ThermalMode::Cool => -cur_mag,
                    };
                    scene.emitters[idx].set_signed_heat(next);
                }
            }
        });

        let signed_h = scene.emitters[idx].signed_heat();
        if signed_h.abs() > 1e-4 {
            let mut mag = signed_h.abs();
            slider_row(
                ui,
                pal,
                "Thermal power",
                format!("{mag:.2}"),
                &mut mag,
                0.10..=MAX_HEAT_POWER,
            );
            scene.emitters[idx].set_signed_heat(mag * signed_h.signum());
        }

        let mut jet = scene.emitters[idx].jet_power();
        slider_row(
            ui,
            pal,
            "Jet thrust",
            format!("{jet:.2}"),
            &mut jet,
            0.0..=MAX_JET_POWER,
        );
        scene.emitters[idx].set_jet_power(jet);
        if scene.emitters[idx].is_directional() {
            let mut deg = scene.emitters[idx].angle_deg();
            slider_row(
                ui,
                pal,
                "Angle",
                format!("{deg:.0}°"),
                &mut deg,
                0.0..=360.0,
            );
            scene.emitters[idx].set_angle_deg(deg);
        }

        let side = sim_side_pt.max(1.0);
        let mut r_uv = scene.emitters[idx].radius_uv();
        let old_r_uv = r_uv;
        slider_row(
            ui,
            pal,
            "Radius",
            format!("{:.0} px", r_uv * side),
            &mut r_uv,
            EMITTER_RADIUS_UV_MIN..=EMITTER_RADIUS_UV_MAX,
        );
        if (r_uv - old_r_uv).abs() > 1e-6 {
            scene.emitters[idx].set_radius_uv(r_uv);
        }

        if action_btn(
            ui,
            pal,
            Some(Icon::Trash),
            "Delete emitter",
            vec2(ui.available_width(), 30.0),
            true,
        ) {
            scene.remove_emitter(idx);
        }
    });
}
