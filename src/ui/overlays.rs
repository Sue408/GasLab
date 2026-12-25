use crate::config::SolverMode;
use crate::fluid::emitter::{EmitterGpu, MatterKind, ThermalMode};
use crate::fluid::fields::SimStats;
use crate::fluid::forces::SolidForceGpu;
use crate::fluid::solid::{ShapeGpu, SolidMotion};
use crate::input::solid_rot_handle_uv;
use crate::layout::WorkspaceLayout;
use crate::scales::compute_aero_forces;
use crate::scene::SceneObjects;
use egui::{
    Align2, Area, Color32, Context, CornerRadius, FontId, Id, Order, Painter, Pos2, Rect, Shape,
    Stroke, StrokeKind, pos2, vec2,
};

fn emitter_rgb(e: EmitterGpu) -> [u8; 3] {
    if e.is_one_shot() {
        return [251, 191, 36];
    }
    if e.is_acoustic() && e.matter() == MatterKind::None {
        return [56, 189, 248];
    }
    let smoke_rgb = if e.matter() == MatterKind::Smoke {
        e.color_rgb_u8()
    } else {
        [0; 3]
    };
    crate::tool::emitter_overlay_rgb_u8(e.matter(), e.thermal_mode(), smoke_rgb)
}

fn paint_dashed_circle(painter: &Painter, center: Pos2, radius: f32, stroke: Stroke) {
    let segs = ((radius * 0.65).round() as usize).clamp(12, 32);
    let step = std::f32::consts::TAU / segs as f32;
    let dash = step * 0.56;
    for k in 0..segs {
        let a0 = k as f32 * step;
        let a1 = a0 + dash;
        let p0 = pos2(center.x + radius * a0.cos(), center.y + radius * a0.sin());
        let p1 = pos2(center.x + radius * a1.cos(), center.y + radius * a1.sin());
        painter.line_segment([p0, p1], stroke);
    }
}

fn paint_arrowhead(
    painter: &Painter,
    tip: Pos2,
    ux: f32,
    uy: f32,
    len: f32,
    half_w: f32,
    col: Color32,
) {
    let px = -uy;
    let py = ux;
    let base = pos2(tip.x - ux * len, tip.y - uy * len);
    let left = pos2(base.x + px * half_w, base.y + py * half_w);
    let right = pos2(base.x - px * half_w, base.y - py * half_w);
    painter.add(Shape::convex_polygon(
        vec![tip, left, right],
        col,
        Stroke::NONE,
    ));
}

#[allow(clippy::too_many_arguments)]
fn draw_single_emitter(
    painter: &Painter,
    sim: egui::Rect,
    e: EmitterGpu,
    is_preview: bool,
    is_selected: bool,
    is_hovered: bool,
    tool_active: bool,
    expired: bool,
) {
    if !e.is_active() {
        return;
    }
    let [u, v] = e.pos();
    let center = pos2(sim.min.x + u * sim.width(), sim.min.y + v * sim.height());
    let radius = (e.radius_uv() * sim.width()).max(6.0);
    let [r, g, b] = if expired {
        [148, 163, 184]
    } else {
        emitter_rgb(e)
    };
    let interactive = is_preview || is_selected || is_hovered || tool_active;

    if !interactive {
        // Understated scientific instrument reticle in observation mode: zero disc wash,
        // subtle thin ring + tiny center core + crisp miniature directional arrow.
        let (ring_a, core_a) = if expired {
            (58, 88)
        } else if e.is_one_shot() {
            (95, 145)
        } else {
            (118, 175)
        };
        let ring_col = Color32::from_rgba_unmultiplied(r, g, b, ring_a);
        let core_col = Color32::from_rgba_unmultiplied(r, g, b, core_a);
        let tr = radius.min(14.0);
        if e.is_one_shot() || e.is_pulsed() {
            paint_dashed_circle(painter, center, tr, Stroke::new(1.0, ring_col));
        } else if e.is_acoustic() {
            painter.circle_stroke(center, tr, Stroke::new(1.1, ring_col));
            painter.circle_stroke(
                center,
                tr * 0.55,
                Stroke::new(0.9, Color32::from_rgba_unmultiplied(r, g, b, 90)),
            );
        } else {
            painter.circle_stroke(center, tr, Stroke::new(1.0, ring_col));
        }

        // 4 subtle cardinal ticks on the reticle
        for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            painter.line_segment(
                [
                    pos2(center.x + dx * (tr - 2.0), center.y + dy * (tr - 2.0)),
                    pos2(center.x + dx * (tr + 1.5), center.y + dy * (tr + 1.5)),
                ],
                Stroke::new(1.0, ring_col),
            );
        }

        if e.is_directional() {
            let [ux, uy] = e.dir_unit();
            let shaft_len = tr + 9.0;
            let tip = pos2(center.x + ux * shaft_len, center.y + uy * shaft_len);
            let shaft_end = pos2(tip.x - ux * 5.0, tip.y - uy * 5.0);
            painter.line_segment(
                [pos2(center.x + ux * 3.0, center.y + uy * 3.0), shaft_end],
                Stroke::new(1.2, core_col),
            );
            paint_arrowhead(painter, tip, ux, uy, 5.5, 2.7, core_col);
        }

        if e.is_acoustic() && e.matter() == MatterKind::None {
            painter.circle_filled(center, 2.2, core_col);
        } else {
            match e.thermal_mode() {
                ThermalMode::Heat => {
                    let s = 3.0;
                    let hc = Stroke::new(1.3, Color32::from_rgba_unmultiplied(251, 113, 133, 185));
                    painter.line_segment([center + vec2(-s, 0.0), center + vec2(s, 0.0)], hc);
                    painter.line_segment([center + vec2(0.0, -s), center + vec2(0.0, s)], hc);
                }
                ThermalMode::Cool => {
                    let s = 3.0;
                    let cc = Stroke::new(1.3, Color32::from_rgba_unmultiplied(125, 211, 252, 185));
                    painter.line_segment([center + vec2(-s, 0.0), center + vec2(s, 0.0)], cc);
                }
                ThermalMode::Off => {
                    painter.circle_filled(center, 2.0, core_col);
                }
            }
        }
        return;
    }

    // Active / editing / hovered / selected mode: crisp dashed influence radius + hub + vector
    let alpha = if is_preview || is_selected || is_hovered {
        235
    } else {
        195
    };
    let ring_col = if is_selected || is_hovered {
        Color32::from_rgba_unmultiplied(245, 248, 252, 235)
    } else {
        Color32::from_rgba_unmultiplied(r, g, b, alpha)
    };
    let accent_col = Color32::from_rgba_unmultiplied(r, g, b, alpha);

    // Subtle dashed outer influence boundary (no heavy translucent disc obscuring the flow)
    paint_dashed_circle(
        painter,
        center,
        radius,
        Stroke::new(if is_selected || is_hovered { 1.4 } else { 1.1 }, ring_col),
    );
    // Crisp inner precision hub
    let hub_r = 4.5_f32.min(radius * 0.45);
    painter.circle_filled(
        center,
        hub_r,
        Color32::from_rgba_unmultiplied(18, 18, 18, 180),
    );
    painter.circle_stroke(center, hub_r, Stroke::new(1.3, ring_col));

    if e.is_directional() {
        let [ux, uy] = e.dir_unit();
        let shaft_len = radius + 12.0;
        let tip = pos2(center.x + ux * shaft_len, center.y + uy * shaft_len);
        let start = pos2(center.x + ux * hub_r, center.y + uy * hub_r);
        let shaft_end = pos2(tip.x - ux * 6.5, tip.y - uy * 6.5);
        painter.line_segment([start, shaft_end], Stroke::new(1.5, accent_col));
        paint_arrowhead(painter, tip, ux, uy, 7.0, 3.4, accent_col);
        if is_selected && tool_active {
            painter.circle_filled(tip, 3.5, Color32::WHITE);
            painter.circle_stroke(tip, 3.5, Stroke::new(1.2, accent_col));
        }
    }

    if e.is_acoustic() && e.matter() == MatterKind::None {
        painter.circle_filled(center, 2.2, accent_col);
    } else {
        match e.thermal_mode() {
            ThermalMode::Heat => {
                let s = 3.2;
                let hc = Stroke::new(1.4, Color32::from_rgba_unmultiplied(251, 113, 133, alpha));
                painter.line_segment([center + vec2(-s, 0.0), center + vec2(s, 0.0)], hc);
                painter.line_segment([center + vec2(0.0, -s), center + vec2(0.0, s)], hc);
            }
            ThermalMode::Cool => {
                let s = 3.2;
                let cc = Stroke::new(1.4, Color32::from_rgba_unmultiplied(125, 211, 252, alpha));
                painter.line_segment([center + vec2(-s, 0.0), center + vec2(s, 0.0)], cc);
            }
            ThermalMode::Off => {
                painter.circle_filled(center, 1.8, accent_col);
            }
        }
    }

    if is_selected {
        painter.circle_stroke(
            center,
            radius + 3.0,
            Stroke::new(1.1, Color32::from_rgba_unmultiplied(45, 212, 191, 210)),
        );
    } else if is_hovered {
        painter.circle_stroke(
            center,
            radius + 2.5,
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(248, 113, 113, 190)),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_emitter_overlays(
    ctx: &Context,
    layout: &WorkspaceLayout,
    emitters: &[EmitterGpu],
    preview: Option<EmitterGpu>,
    selected_idx: Option<usize>,
    hovered_idx: Option<usize>,
    emitter_tool_active: bool,
    clean_view: bool,
    time_sec: f32,
) {
    if (clean_view && preview.is_none()) || (emitters.is_empty() && preview.is_none()) {
        return;
    }
    let sim = layout.sim_viewport.to_egui();
    Area::new(Id::unique("emitter_overlays"))
        .fixed_pos(sim.min)
        .order(Order::Background)
        .interactable(false)
        .show(ctx, |ui| {
            ui.set_min_size(sim.size());
            ui.set_max_size(sim.size());
            let painter = ui.painter().with_clip_rect(sim);
            if !clean_view {
                for (idx, &e) in emitters.iter().enumerate() {
                    draw_single_emitter(
                        &painter,
                        sim,
                        e,
                        false,
                        selected_idx == Some(idx),
                        hovered_idx == Some(idx),
                        emitter_tool_active,
                        e.is_one_shot_expired(time_sec),
                    );
                }
            }
            if let Some(p) = preview {
                draw_single_emitter(&painter, sim, p, true, false, false, true, false);
            }
        });
}

/// Draws compact mechanical bearing pins on `Pinned` rotors and subtle markers on `Free` bodies.
pub fn draw_dynamic_solid_markers(
    ctx: &Context,
    layout: &WorkspaceLayout,
    shapes: &[ShapeGpu],
    is_light_chamber: bool,
    clean_view: bool,
) {
    if clean_view || !shapes.iter().any(|s| s.is_dynamic()) {
        return;
    }
    let sim = layout.sim_viewport.to_egui();
    let pin_bg = if is_light_chamber {
        Color32::from_rgba_unmultiplied(245, 245, 245, 225)
    } else {
        Color32::from_rgba_unmultiplied(24, 26, 30, 230)
    };
    let pin_ring = if is_light_chamber {
        Color32::from_rgb(30, 41, 59)
    } else {
        Color32::from_rgb(226, 232, 240)
    };
    let free_col = if is_light_chamber {
        Color32::from_rgb(15, 118, 110)
    } else {
        Color32::from_rgb(45, 212, 191)
    };

    Area::new(Id::unique("dynamic_solid_markers"))
        .fixed_pos(sim.min)
        .order(Order::Background)
        .interactable(false)
        .show(ctx, |ui| {
            ui.set_min_size(sim.size());
            ui.set_max_size(sim.size());
            let painter = ui.painter().with_clip_rect(sim);
            for &s in shapes {
                let c_uv = s.center();
                let c = pos2(
                    sim.min.x + c_uv[0] * sim.width(),
                    sim.min.y + c_uv[1] * sim.height(),
                );
                match s.motion() {
                    SolidMotion::Pinned => {
                        painter.circle_filled(c, 5.2, pin_bg);
                        painter.circle_stroke(c, 5.2, Stroke::new(1.4, pin_ring));
                        painter.circle_filled(c, 2.0, pin_ring);
                    }
                    SolidMotion::Free => {
                        let d = 4.2;
                        let pts = vec![
                            pos2(c.x, c.y - d),
                            pos2(c.x + d, c.y),
                            pos2(c.x, c.y + d),
                            pos2(c.x - d, c.y),
                        ];
                        painter.add(Shape::convex_polygon(
                            pts,
                            pin_bg,
                            Stroke::new(1.2, free_col),
                        ));
                    }
                    SolidMotion::Fixed => {}
                }
            }
        });
}

/// Draws a direct-manipulation rotation stem & knob on the currently selected non-circle obstacle.
pub fn draw_selected_solid_handle(
    ctx: &Context,
    layout: &WorkspaceLayout,
    shape: Option<ShapeGpu>,
    solid_tool_active: bool,
    is_light_chamber: bool,
    clean_view: bool,
) {
    let Some(s) = shape else { return };
    if !solid_tool_active || clean_view {
        return;
    }
    let sim = layout.sim_viewport.to_egui();
    let Some(h_uv) = solid_rot_handle_uv(&s, sim.width()) else {
        return;
    };
    let c_uv = s.center();
    let c = pos2(
        sim.min.x + c_uv[0] * sim.width(),
        sim.min.y + c_uv[1] * sim.height(),
    );
    let h = pos2(
        sim.min.x + h_uv[0] * sim.width(),
        sim.min.y + h_uv[1] * sim.height(),
    );
    let accent = if is_light_chamber {
        Color32::from_rgb(15, 118, 110)
    } else {
        Color32::from_rgb(45, 212, 191)
    };

    Area::new(Id::unique("solid_rot_handle"))
        .fixed_pos(sim.min)
        .order(Order::Middle)
        .interactable(false)
        .show(ctx, |ui| {
            ui.set_min_size(sim.size());
            ui.set_max_size(sim.size());
            let painter = ui.painter().with_clip_rect(sim);
            painter.line_segment([c, h], Stroke::new(1.4, accent));
            painter.circle_filled(h, 4.5, Color32::WHITE);
            painter.circle_stroke(h, 4.5, Stroke::new(1.6, accent));
            painter.text(
                h + vec2(8.0, -8.0),
                Align2::LEFT_CENTER,
                format!("{:.0}°", s.angle_deg()),
                FontId::monospace(10.5),
                accent,
            );
        });
}

fn paint_dashed_segment(painter: &Painter, a: Pos2, b: Pos2, stroke: Stroke) {
    let d = b - a;
    let len = d.length();
    if len < 3.0 {
        return;
    }
    let dir = d / len;
    let mut t = 0.0_f32;
    while t < len {
        let t1 = (t + 4.0).min(len);
        painter.line_segment([a + dir * t, a + dir * t1], stroke);
        t += 7.5;
    }
}

/// Draws live aerodynamic Lift (green), Drag (red), Resultant (white/ink), and Torque arc
/// vectors directly on the currently selected obstacle.
#[allow(clippy::too_many_arguments)]
pub fn draw_selected_solid_forces(
    ctx: &Context,
    layout: &WorkspaceLayout,
    scene: &SceneObjects,
    raw_force: Option<SolidForceGpu>,
    solver_mode: SolverMode,
    stats: SimStats,
    domain_m: f32,
    solid_tool_active: bool,
    is_light_chamber: bool,
    clean_view: bool,
) {
    if !solid_tool_active || clean_view {
        return;
    }
    let (Some(idx), Some(raw)) = (scene.selected_solid_idx(), raw_force) else {
        return;
    };
    let Some(&shape) = scene.shapes.get(idx) else {
        return;
    };
    let aero = compute_aero_forces(raw, solver_mode, scene, stats, domain_m);
    let f_mag = (aero.fx_nm * aero.fx_nm + aero.fy_nm * aero.fy_nm).sqrt();
    let f_min = if solver_mode == SolverMode::Compressible {
        1.0
    } else {
        1e-4
    };
    if !f_mag.is_finite() || f_mag < f_min {
        return;
    }

    let sim = layout.sim_viewport.to_egui();
    let c_uv = shape.center();
    let origin = pos2(
        sim.min.x + c_uv[0] * sim.width(),
        sim.min.y + c_uv[1] * sim.height(),
    );

    // Unified log-compressed arrow scale so Lift, Drag, and Resultant preserve true angle.
    let f_ref = if solver_mode == SolverMode::Compressible {
        2500.0
    } else {
        0.35
    };
    let total_len = (24.0 + 62.0 * (1.0 + f_mag / f_ref).ln().min(2.6) / 2.6).clamp(24.0, 96.0);
    let px_per_n = total_len / f_mag;

    let lift_vec = vec2(aero.lift_dir[0], aero.lift_dir[1]) * (aero.lift_nm * px_per_n);
    let drag_vec = vec2(aero.flow_dir[0], aero.flow_dir[1]) * (aero.drag_nm * px_per_n);
    let res_vec = vec2(aero.fx_nm, aero.fy_nm) * px_per_n;

    let lift_col = if is_light_chamber {
        Color32::from_rgb(5, 150, 105)
    } else {
        Color32::from_rgb(52, 224, 160)
    };
    let drag_col = if is_light_chamber {
        Color32::from_rgb(220, 38, 38)
    } else {
        Color32::from_rgb(252, 102, 102)
    };
    let res_col = if is_light_chamber {
        Color32::from_rgb(22, 24, 28)
    } else {
        Color32::from_rgb(250, 252, 255)
    };
    let halo_col = if is_light_chamber {
        Color32::from_rgba_unmultiplied(255, 255, 255, 225)
    } else {
        Color32::from_rgba_unmultiplied(12, 14, 18, 225)
    };
    let guide_col = if is_light_chamber {
        Color32::from_rgba_unmultiplied(24, 24, 27, 115)
    } else {
        Color32::from_rgba_unmultiplied(240, 244, 248, 130)
    };
    let guide_halo = if is_light_chamber {
        Color32::from_rgba_unmultiplied(255, 255, 255, 150)
    } else {
        Color32::from_rgba_unmultiplied(12, 14, 18, 175)
    };
    let badge_bg = if is_light_chamber {
        Color32::from_rgba_unmultiplied(255, 255, 255, 230)
    } else {
        Color32::from_rgba_unmultiplied(16, 18, 22, 228)
    };

    Area::new(Id::unique("solid_aero_vectors"))
        .fixed_pos(sim.min)
        .order(Order::Middle)
        .interactable(false)
        .show(ctx, |ui| {
            ui.set_min_size(sim.size());
            ui.set_max_size(sim.size());
            let painter = ui.painter().with_clip_rect(sim);

            let l_len = lift_vec.length();
            let d_len = drag_vec.length();
            let r_len = res_vec.length();

            // Dark-haloed dashed parallelogram completing Lift + Drag = Resultant
            if l_len >= 12.0 && d_len >= 12.0 {
                let res_tip = origin + res_vec;
                paint_dashed_segment(
                    &painter,
                    origin + lift_vec,
                    res_tip,
                    Stroke::new(3.0, guide_halo),
                );
                paint_dashed_segment(
                    &painter,
                    origin + drag_vec,
                    res_tip,
                    Stroke::new(3.0, guide_halo),
                );
                paint_dashed_segment(
                    &painter,
                    origin + lift_vec,
                    res_tip,
                    Stroke::new(1.3, guide_col),
                );
                paint_dashed_segment(
                    &painter,
                    origin + drag_vec,
                    res_tip,
                    Stroke::new(1.3, guide_col),
                );
            }

            let draw_vec =
                |v: egui::Vec2, width: f32, head: f32, col: Color32, tag: Option<&str>| {
                    let len = v.length();
                    if len < 10.0 {
                        return;
                    }
                    let u = v / len;
                    let tip = origin + v;
                    let shaft_end = tip - u * (head * 0.78);
                    // Outer dark halo casing guarantees crisp contrast over white Mach 1.0 zones
                    let halo_tip = tip + u * 2.0;
                    painter.line_segment([origin, shaft_end], Stroke::new(width + 2.8, halo_col));
                    paint_arrowhead(
                        &painter,
                        halo_tip,
                        u.x,
                        u.y,
                        head + 3.2,
                        head * 0.50 + 1.8,
                        halo_col,
                    );
                    painter.line_segment([origin, shaft_end], Stroke::new(width, col));
                    paint_arrowhead(&painter, tip, u.x, u.y, head, head * 0.50, col);
                    if let Some(lbl) = tag {
                        let lbl_pos = tip + u * 13.0;
                        let br = Rect::from_center_size(lbl_pos, vec2(17.0, 16.0));
                        painter.rect_filled(br, CornerRadius::same(3), badge_bg);
                        painter.rect_stroke(
                            br,
                            CornerRadius::same(3),
                            Stroke::new(1.0, col),
                            StrokeKind::Inside,
                        );
                        painter.text(
                            lbl_pos,
                            Align2::CENTER_CENTER,
                            lbl,
                            FontId::monospace(10.5),
                            col,
                        );
                    }
                };

            draw_vec(drag_vec, 2.6, 10.5, drag_col, Some("D"));
            draw_vec(lift_vec, 2.6, 10.5, lift_col, Some("L"));
            if r_len >= 12.0 && l_len >= 10.0 && d_len >= 10.0 {
                draw_vec(res_vec, 3.2, 12.5, res_col, Some("F"));
            }

            // Bold halo-cased pitching torque arc around centroid when torque is significant
            let tau_thresh = f_mag * (raw.ref_len * domain_m * 0.04).max(1e-4);
            if aero.torque_nmm.abs() > tau_thresh {
                let arc_r = 18.0_f32;
                let dir = aero.torque_nmm.signum(); // +1 = clockwise (nose-up in +y-down UV)
                let a0 = -std::f32::consts::FRAC_PI_2 - dir * 0.68;
                let a1 = -std::f32::consts::FRAC_PI_2 + dir * 0.68;
                let segs = 14usize;
                let tau_col = Color32::from_rgb(245, 185, 66);
                let mut prev = pos2(origin.x + arc_r * a0.cos(), origin.y + arc_r * a0.sin());
                for s in 1..=segs {
                    let t = s as f32 / segs as f32;
                    let a = a0 + (a1 - a0) * t;
                    let cur = pos2(origin.x + arc_r * a.cos(), origin.y + arc_r * a.sin());
                    painter.line_segment([prev, cur], Stroke::new(4.4, halo_col));
                    prev = cur;
                }
                prev = pos2(origin.x + arc_r * a0.cos(), origin.y + arc_r * a0.sin());
                for s in 1..=segs {
                    let t = s as f32 / segs as f32;
                    let a = a0 + (a1 - a0) * t;
                    let cur = pos2(origin.x + arc_r * a.cos(), origin.y + arc_r * a.sin());
                    painter.line_segment([prev, cur], Stroke::new(2.1, tau_col));
                    prev = cur;
                }
                let tx = -a1.sin() * dir;
                let ty = a1.cos() * dir;
                paint_arrowhead(
                    &painter,
                    prev + vec2(tx, ty) * 1.4,
                    tx,
                    ty,
                    9.0,
                    4.4,
                    halo_col,
                );
                paint_arrowhead(&painter, prev, tx, ty, 7.2, 3.4, tau_col);
            }

            painter.circle_filled(origin, 4.6, halo_col);
            painter.circle_filled(origin, 3.2, res_col);
        });
}
