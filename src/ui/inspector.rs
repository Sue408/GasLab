use crate::fluid::boundary::BoundaryKind;
use crate::fluid::emitter::EmitterKind;
use crate::fluid::fields::srgb_to_oklab;
use crate::scene::{SceneObjects, Selection};
use crate::tool::{TRACER_SWATCHES, ToolState};
use crate::ui::theme;
use crate::ui::widgets::{label_row, seg_btn, segmented_pair, slider_row};
use egui::{Button, Color32, CornerRadius, RichText, Sense, Stroke, vec2};

pub fn draw_swatch_picker(ui: &mut egui::Ui, swatch_idx: &mut usize) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 7.0;
        for (idx, sw) in TRACER_SWATCHES.iter().enumerate() {
            let c = Color32::from_rgb(sw.rgb[0], sw.rgb[1], sw.rgb[2]);
            let (r, resp) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::click());
            ui.painter().circle_filled(r.center(), 8.0, c);
            if idx == *swatch_idx {
                ui.painter()
                    .circle_stroke(r.center(), 8.5, Stroke::new(1.8, Color32::WHITE));
            }
            if resp.on_hover_text(sw.name).clicked() {
                *swatch_idx = idx;
            }
        }
    });
}

fn compact_action_btn(ui: &mut egui::Ui, label: &str, w: f32, danger: bool) -> bool {
    let text_col = if danger {
        Color32::from_rgb(251, 113, 133)
    } else {
        theme::TEXT
    };
    let btn = Button::new(RichText::new(label).size(10.5).color(text_col))
        .fill(theme::BG_BUTTON)
        .stroke(Stroke::new(1.0, theme::LINE))
        .corner_radius(CornerRadius::same(8))
        .min_size(vec2(w, 22.0));
    ui.add(btn).clicked()
}

pub fn draw_selected_solid(ui: &mut egui::Ui, scene: &mut SceneObjects) {
    let Some(idx) = scene.selected_solid_idx() else {
        return;
    };
    let shape = scene.shapes[idx];
    let title = if shape.is_circle() { "Circle" } else { "Rect" };
    ui.add_space(4.0);
    ui.separator();
    label_row(ui, "Selected", title);

    if shape.is_circle() {
        let mut r_pct = shape.geom[2] * 100.0;
        slider_row(ui, "Radius", format!("{r_pct:.1}%"), &mut r_pct, 1.2..=45.0);
        scene.shapes[idx].set_radius(r_pct / 100.0);
    } else {
        let mut w_pct = shape.geom[2] * 200.0;
        let mut h_pct = shape.geom[3] * 200.0;
        slider_row(ui, "Width", format!("{w_pct:.0}%"), &mut w_pct, 2.4..=90.0);
        slider_row(ui, "Height", format!("{h_pct:.0}%"), &mut h_pct, 2.4..=90.0);
        scene.shapes[idx].set_half_extents(w_pct / 200.0, h_pct / 200.0);
    }

    ui.add_space(2.0);
    if compact_action_btn(ui, "Delete obstacle · Del", ui.available_width(), true) {
        scene.remove_solid(idx);
    }
}

pub fn draw_selected_boundary(ui: &mut egui::Ui, tool: &mut ToolState, scene: &mut SceneObjects) {
    let Some((idx, port)) = scene.selected_boundary_port() else {
        return;
    };
    ui.add_space(4.0);
    ui.separator();
    label_row(
        ui,
        "Selected",
        &format!("{} {}", port.edge.label(), port.kind.label()),
    );

    let mut pos_pct = port.center_pct();
    let mut width_pct = port.width_pct();
    let old_pos = pos_pct;
    let old_width = width_pct;
    slider_row(
        ui,
        "Position",
        format!("{pos_pct:.0}%"),
        &mut pos_pct,
        0.0..=100.0,
    );
    slider_row(
        ui,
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
        slider_row(ui, "Speed", format!("{spd:.2}"), &mut spd, 0.10..=2.50);
        scene.boundary.set_port_speed(idx, spd);
        tool.boundary_brush_speed = spd;
    }

    ui.add_space(2.0);
    ui.horizontal(|ui| {
        let w = (ui.available_width() - 6.0) * 0.5;
        let flip_lbl = if port.kind == BoundaryKind::Inflow {
            "-> Outflow"
        } else {
            "-> Inflow"
        };
        if compact_action_btn(ui, flip_lbl, w, false) {
            let next = scene
                .boundary
                .toggle_port_kind(idx, tool.boundary_brush_speed);
            scene.selection = next.map(Selection::Boundary);
        }
        if compact_action_btn(ui, "Delete · Del", w, true) {
            scene.remove_boundary(idx);
        }
    });
}

pub fn draw_selected_emitter(ui: &mut egui::Ui, scene: &mut SceneObjects, sim_side_pt: f32) {
    let Some(idx) = scene.selected_emitter_idx() else {
        return;
    };
    let em = scene.emitters[idx];
    let Some(kind) = em.kind() else { return };

    ui.add_space(4.0);
    ui.separator();
    label_row(ui, "Selected", kind.label());

    match kind {
        EmitterKind::Nozzle => {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 7.0;
                for sw in TRACER_SWATCHES {
                    let c = Color32::from_rgb(sw.rgb[0], sw.rgb[1], sw.rgb[2]);
                    let (r, resp) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::click());
                    ui.painter().circle_filled(r.center(), 8.0, c);
                    if resp.on_hover_text(sw.name).clicked() {
                        scene.emitters[idx].set_color_oklab(srgb_to_oklab(sw.rgb_f32()));
                    }
                }
            });
            ui.add_space(3.0);
            let mut is_jet = em.is_directional();
            let w = (ui.available_width() - 6.0) * 0.5;
            ui.horizontal(|ui| {
                if seg_btn(ui, "Passive", !is_jet, vec2(w, 22.0)) {
                    is_jet = false;
                    scene.emitters[idx].set_dir([0.0, 0.0]);
                }
                if seg_btn(ui, "Jet", is_jet, vec2(w, 22.0)) {
                    if !is_jet {
                        scene.emitters[idx].set_dir([1.0, 0.0]);
                    }
                    is_jet = true;
                }
            });
            if is_jet {
                let mut deg = scene.emitters[idx].angle_deg();
                slider_row(ui, "Angle", format!("{deg:.0}°"), &mut deg, 0.0..=360.0);
                scene.emitters[idx].set_angle_deg(deg);
            }
        }
        EmitterKind::Fan => {
            let mut deg = em.angle_deg();
            slider_row(ui, "Angle", format!("{deg:.0}°"), &mut deg, 0.0..=360.0);
            scene.emitters[idx].set_angle_deg(deg);
        }
        EmitterKind::Heat | EmitterKind::Cool => {
            let mut is_heat = kind == EmitterKind::Heat;
            segmented_pair(ui, ("Heat", true), ("Cool", false), &mut is_heat);
            scene.emitters[idx].set_kind(if is_heat {
                EmitterKind::Heat
            } else {
                EmitterKind::Cool
            });
        }
    }

    let mut strength = em.strength();
    let strength_lbl = match kind {
        EmitterKind::Nozzle => "Output",
        EmitterKind::Fan => "Thrust",
        EmitterKind::Heat | EmitterKind::Cool => "Power",
    };
    slider_row(
        ui,
        strength_lbl,
        format!("{strength:.2}"),
        &mut strength,
        0.05..=1.0,
    );
    scene.emitters[idx].set_strength(strength);

    let mut r_px = (em.radius_uv() * sim_side_pt.max(1.0)).clamp(8.0, 48.0);
    slider_row(ui, "Radius", format!("{r_px:.0} px"), &mut r_px, 8.0..=48.0);
    scene.emitters[idx].set_radius_uv(r_px / sim_side_pt.max(1.0));

    ui.add_space(2.0);
    if compact_action_btn(ui, "Delete emitter · Del", ui.available_width(), true) {
        scene.remove_emitter(idx);
    }
}
