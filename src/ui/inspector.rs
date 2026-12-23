use egui::{Button, Color32, CornerRadius, RichText, Sense, Stroke, vec2};

use crate::config::SolverMode;
use crate::fluid::boundary::BoundaryKind;
use crate::fluid::emitter::{
    MAX_HEAT_POWER, MAX_JET_POWER, MAX_MATTER_RATE, MatterKind, ThermalMode,
};
use crate::fluid::fields::srgb_to_oklab;
use crate::scene::{SceneObjects, Selection};
use crate::tool::{TRACER_SWATCHES, ToolState};
use crate::ui::theme::Palette;
use crate::ui::widgets::{label_row, seg_btn, slider_row};
use crate::units::format_inflow_setting;

pub fn draw_swatch_picker(ui: &mut egui::Ui, pal: Palette, swatch_idx: &mut usize) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 7.0;
        for (idx, sw) in TRACER_SWATCHES.iter().enumerate() {
            let c = Color32::from_rgb(sw.rgb[0], sw.rgb[1], sw.rgb[2]);
            let (r, resp) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::click());
            ui.painter().circle_filled(r.center(), 7.5, c);
            if idx == *swatch_idx {
                ui.painter()
                    .circle_stroke(r.center(), 8.5, Stroke::new(1.8, pal.text));
            }
            if resp.on_hover_text(sw.name).clicked() {
                *swatch_idx = idx;
            }
        }
    });
}

fn compact_action_btn(ui: &mut egui::Ui, pal: Palette, label: &str, w: f32, danger: bool) -> bool {
    let text_col = if danger { pal.danger } else { pal.text };
    let fill = if danger {
        pal.danger_soft
    } else {
        pal.pane_alt
    };
    let btn = Button::new(RichText::new(label).size(11.0).color(text_col))
        .fill(fill)
        .stroke(Stroke::new(1.0, pal.hairline))
        .corner_radius(CornerRadius::same(4))
        .min_size(vec2(w, 24.0));
    ui.add(btn).clicked()
}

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
    ui.add_space(4.0);
    ui.separator();
    label_row(ui, pal, "Selected", shape.label());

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

    ui.add_space(2.0);
    if compact_action_btn(ui, pal, "Delete obstacle · Del", ui.available_width(), true) {
        scene.remove_solid(idx);
    }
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
    ui.add_space(4.0);
    ui.separator();
    label_row(
        ui,
        pal,
        "Selected",
        &format!("{} {}", port.edge.label(), port.kind.label()),
    );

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
        let mut spd = port.speed;
        let lbl = if solver_mode == SolverMode::Compressible {
            "Inlet"
        } else {
            "Speed"
        };
        slider_row(
            ui,
            pal,
            lbl,
            format_inflow_setting(spd, solver_mode, domain_m),
            &mut spd,
            0.10..=2.50,
        );
        scene.boundary.set_port_speed(idx, spd);
        tool.boundary_brush_speed = spd;
    }

    ui.add_space(2.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let w = (ui.available_width() - 4.0) * 0.5;
        let flip_lbl = if port.kind == BoundaryKind::Inflow {
            "-> Outflow"
        } else {
            "-> Inflow"
        };
        if compact_action_btn(ui, pal, flip_lbl, w, false) {
            let next = scene
                .boundary
                .toggle_port_kind(idx, tool.boundary_brush_speed);
            scene.selection = next.map(Selection::Boundary);
        }
        if compact_action_btn(ui, pal, "Delete · Del", w, true) {
            scene.remove_boundary(idx);
        }
    });
}

pub fn draw_selected_emitter(
    ui: &mut egui::Ui,
    pal: Palette,
    scene: &mut SceneObjects,
    sim_side_pt: f32,
) {
    let Some(idx) = scene.selected_emitter_idx() else {
        return;
    };
    let em = scene.emitters[idx];
    if !em.is_active() {
        return;
    }

    label_row(ui, pal, "Selected", &em.summary_label());
    let w3 = (ui.available_width() - 8.0) / 3.0;

    let matter = em.matter();
    label_row(ui, pal, "Matter", matter.label());
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for m in [MatterKind::None, MatterKind::Smoke, MatterKind::Fuel] {
            if seg_btn(ui, pal, m.label(), matter == m, vec2(w3, 22.0)) {
                scene.emitters[idx].set_matter(m, 0.80);
            }
        }
    });
    if matter == MatterKind::Smoke {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 7.0;
            for sw in TRACER_SWATCHES {
                let c = Color32::from_rgb(sw.rgb[0], sw.rgb[1], sw.rgb[2]);
                let (r, resp) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::click());
                ui.painter().circle_filled(r.center(), 7.5, c);
                if resp.on_hover_text(sw.name).clicked() {
                    scene.emitters[idx].set_color_oklab(srgb_to_oklab(sw.rgb_f32()));
                }
            }
        });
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

    let tmode = scene.emitters[idx].thermal_mode();
    label_row(ui, pal, "Thermal", tmode.label());
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for t in [ThermalMode::Off, ThermalMode::Heat, ThermalMode::Cool] {
            if seg_btn(ui, pal, t.label(), tmode == t, vec2(w3, 22.0)) {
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

    let mut r_px = (em.radius_uv() * sim_side_pt.max(1.0)).clamp(8.0, 48.0);
    slider_row(
        ui,
        pal,
        "Radius",
        format!("{r_px:.0} px"),
        &mut r_px,
        8.0..=48.0,
    );
    scene.emitters[idx].set_radius_uv(r_px / sim_side_pt.max(1.0));

    ui.add_space(2.0);
    if compact_action_btn(ui, pal, "Delete emitter · Del", ui.available_width(), true) {
        scene.remove_emitter(idx);
    }
}
