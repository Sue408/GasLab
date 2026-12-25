use egui::{
    Align2, Area, Color32, Context, CornerRadius, FontId, Frame, Id, Margin, Order, Rect, Sense,
    Stroke, StrokeKind, pos2, vec2,
};

use crate::config::{CanvasStyle, SolverMode, ViewKind};
use crate::fluid::fields::SimStats;
use crate::render::norm::{
    MACH_NORM_MAX, comp_pressure_norm, comp_temp_norm, low_mach_pressure_norm, low_mach_speed_norm,
    low_mach_temp_norms, low_mach_vort_norm,
};
use crate::scales::{comp_pressure_kpa, comp_temp_k, low_mach_dp_pa, low_mach_temp_c};
use crate::ui::theme::Palette;

#[allow(clippy::too_many_arguments)]
pub fn draw_colorbar(
    ctx: &Context,
    sim: Rect,
    view: ViewKind,
    mode: SolverMode,
    style: CanvasStyle,
    stats: SimStats,
    domain_m: f32,
    pal: Palette,
) {
    let (min_lbl, mid_lbl, max_lbl, mark_t) = colorbar_ticks(view, mode, stats, domain_m);

    Area::new(Id::unique("scientific_colorbar"))
        .fixed_pos(pos2(sim.max.x - 10.0, sim.max.y - 10.0))
        .pivot(Align2::RIGHT_BOTTOM)
        .order(Order::Middle)
        .interactable(false)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(pal.overlay_bg)
                .stroke(Stroke::new(1.0, pal.overlay_stroke))
                .corner_radius(CornerRadius::same(3))
                .inner_margin(Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    let bar_w = 148.0;
                    let bar_h = 8.0;
                    let (bar_r, _) = ui.allocate_exact_size(vec2(bar_w, bar_h), Sense::hover());
                    let (lbl_r, _) = ui.allocate_exact_size(vec2(bar_w, 14.0), Sense::hover());
                    let painter = ui.painter();
                    let steps = 28usize;
                    let seg_w = bar_w / steps as f32;
                    for i in 0..steps {
                        let t = (i as f32 + 0.5) / steps as f32;
                        let c = sample_colorbar(view, mode, style, t);
                        let seg = Rect::from_min_size(
                            pos2(bar_r.min.x + i as f32 * seg_w, bar_r.min.y),
                            vec2(seg_w + 0.6, bar_h),
                        );
                        painter.rect_filled(seg, CornerRadius::ZERO, c);
                    }
                    if let Some(mt) = mark_t {
                        let mx = bar_r.min.x + mt * bar_w;
                        painter.line_segment(
                            [pos2(mx, bar_r.min.y - 1.0), pos2(mx, bar_r.max.y + 1.0)],
                            Stroke::new(1.5, Color32::WHITE),
                        );
                    }
                    painter.rect_stroke(
                        bar_r,
                        CornerRadius::ZERO,
                        Stroke::new(
                            0.8,
                            Color32::from_rgba_unmultiplied_const(255, 255, 255, 70),
                        ),
                        StrokeKind::Inside,
                    );

                    let font = FontId::monospace(10.5);
                    let col = pal.overlay_text;
                    painter.text(
                        pos2(lbl_r.min.x, lbl_r.center().y),
                        Align2::LEFT_CENTER,
                        min_lbl,
                        font.clone(),
                        col,
                    );
                    painter.text(
                        pos2(lbl_r.center().x, lbl_r.center().y),
                        Align2::CENTER_CENTER,
                        mid_lbl,
                        font.clone(),
                        col,
                    );
                    painter.text(
                        pos2(lbl_r.max.x, lbl_r.center().y),
                        Align2::RIGHT_CENTER,
                        max_lbl,
                        font,
                        col,
                    );
                });
        });
}

fn colorbar_ticks(
    view: ViewKind,
    mode: SolverMode,
    stats: SimStats,
    domain_m: f32,
) -> (String, String, String, Option<f32>) {
    match (mode, view) {
        (SolverMode::Compressible, ViewKind::Velocity) => (
            "0.0".into(),
            "Ma 1.0".into(),
            format!("{MACH_NORM_MAX:.1}"),
            Some(1.0 / MACH_NORM_MAX),
        ),
        (SolverMode::Compressible, ViewKind::Pressure) => {
            let p = comp_pressure_norm(stats);
            (
                format!("{:.0}", comp_pressure_kpa(-p)),
                "101".into(),
                format!("{:.0} kPa", comp_pressure_kpa(p)),
                None,
            )
        }
        (SolverMode::Compressible, ViewKind::Vorticity) => {
            ("low".into(), "|∇ρ|".into(), "high".into(), None)
        }
        (SolverMode::Compressible, ViewKind::Temperature) => {
            let t = comp_temp_norm(stats);
            (
                format!("{:.0}", comp_temp_k(-t)),
                "293".into(),
                format!("{:.0} K", comp_temp_k(t)),
                None,
            )
        }
        (_, ViewKind::Velocity) => {
            let max_s = low_mach_speed_norm(stats) * domain_m;
            (
                "0".into(),
                format!("{:.2}", max_s * 0.5),
                format!("{max_s:.2} m/s"),
                None,
            )
        }
        (_, ViewKind::Pressure) => {
            let p = low_mach_dp_pa(low_mach_pressure_norm(stats), domain_m);
            (format!("-{p:.2}"), "0".into(), format!("+{p:.2} Pa"), None)
        }
        (_, ViewKind::Vorticity) => {
            let w = low_mach_vort_norm(stats);
            (format!("-{w:.0}"), "0".into(), format!("+{w:.0} s⁻¹"), None)
        }
        (_, ViewKind::Temperature) => {
            let (t_cold, t_hot) = low_mach_temp_norms(stats);
            (
                format!("{:.0}", low_mach_temp_c(-t_cold)),
                "20".into(),
                format!("{:.0} °C", low_mach_temp_c(t_hot)),
                None,
            )
        }
        (_, ViewKind::Tracer) => ("".into(), "".into(), "".into(), None),
    }
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let k = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * k,
        a[1] + (b[1] - a[1]) * k,
        a[2] + (b[2] - a[2]) * k,
    ]
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn rgb_u8(c: [f32; 3]) -> Color32 {
    Color32::from_rgb(
        (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

fn eval_poly6(t: f32, c: [[f32; 3]; 7]) -> [f32; 3] {
    let mut out = c[6];
    for row in c[..6].iter().rev() {
        for ch in 0..3 {
            out[ch] = out[ch] * t + row[ch];
        }
    }
    [
        out[0].clamp(0.0, 1.0),
        out[1].clamp(0.0, 1.0),
        out[2].clamp(0.0, 1.0),
    ]
}

fn bar_viridis(t: f32) -> [f32; 3] {
    eval_poly6(
        t.clamp(0.0, 1.0),
        [
            [0.2777, 0.0054, 0.3341],
            [0.1051, 1.4046, 1.3846],
            [-0.3309, 0.2148, 0.0951],
            [-4.6342, -5.7991, -19.3324],
            [6.2283, 14.1799, 56.6906],
            [4.7764, -13.7451, -65.3530],
            [-5.4355, 4.6459, 26.3124],
        ],
    )
}

fn bar_turbo(t: f32) -> [f32; 3] {
    let x = t.clamp(0.0, 1.0);
    let x2 = x * x;
    let x3 = x2 * x;
    let x4 = x2 * x2;
    let x5 = x4 * x;
    [
        (0.1357 + 4.6154 * x - 42.6603 * x2 + 132.1311 * x3 - 152.9424 * x4 + 59.2864 * x5)
            .clamp(0.0, 1.0),
        (0.0914 + 2.1942 * x + 4.8430 * x2 - 14.1850 * x3 + 4.2773 * x4 + 2.8296 * x5)
            .clamp(0.0, 1.0),
        (0.1067 + 12.6419 * x - 60.5820 * x2 + 110.3628 * x3 - 89.9031 * x4 + 27.3482 * x5)
            .clamp(0.0, 1.0),
    ]
}

fn bar_inferno(t: f32) -> [f32; 3] {
    eval_poly6(
        t.clamp(0.0, 1.0),
        [
            [0.0002, 0.0017, -0.0195],
            [0.1065, 0.5640, 3.9327],
            [11.6025, -3.9729, -15.9424],
            [-41.7040, 17.4364, 44.3541],
            [77.1629, -33.4024, -81.8073],
            [-71.3194, 32.6261, 73.2095],
            [25.1311, -12.2427, -23.0703],
        ],
    )
}

fn bar_soap_irid(t_in: f32) -> [f32; 3] {
    let t = t_in.clamp(0.0, 1.0);
    let c0 = mix3(
        [0.018, 0.022, 0.046],
        [0.24, 0.30, 0.78],
        smoothstep(0.0, 0.28, t),
    );
    let c1 = mix3(c0, [0.14, 0.84, 0.78], smoothstep(0.24, 0.58, t));
    let c2 = mix3(c1, [0.82, 0.36, 0.78], smoothstep(0.56, 0.82, t));
    mix3(c2, [0.99, 0.90, 0.58], smoothstep(0.78, 1.0, t))
}

fn bar_diverging_style(style: CanvasStyle, view: ViewKind, v: f32) -> [f32; 3] {
    let (mid, neg_c, pos_c) = match style {
        CanvasStyle::Publication => (
            [0.938, 0.936, 0.930],
            [0.230, 0.299, 0.754],
            [0.706, 0.016, 0.150],
        ),
        CanvasStyle::WindTunnel => (
            [0.085, 0.102, 0.128],
            [0.10, 0.48, 0.96],
            [0.96, 0.22, 0.16],
        ),
        CanvasStyle::SoapFilm => {
            let pos = if view == ViewKind::Pressure {
                [0.88, 0.42, 0.84]
            } else {
                [0.96, 0.64, 0.34]
            };
            ([0.028, 0.032, 0.046], [0.20, 0.84, 0.90], pos)
        }
        CanvasStyle::Thermal => (
            [0.055, 0.045, 0.068],
            [0.24, 0.62, 0.94],
            [0.99, 0.72, 0.22],
        ),
        CanvasStyle::Darkroom => match view {
            ViewKind::Pressure => ([0.04, 0.06, 0.09], [0.24, 0.64, 0.96], [0.96, 0.32, 0.42]),
            ViewKind::Vorticity => ([0.04, 0.05, 0.08], [0.64, 0.36, 0.94], [0.96, 0.78, 0.28]),
            _ => ([0.04, 0.06, 0.09], [0.34, 0.78, 0.98], [0.98, 0.42, 0.48]),
        },
    };
    if v < 0.0 {
        mix3(mid, neg_c, -v)
    } else {
        mix3(mid, pos_c, v)
    }
}

const SCHLIEREN_GRAD_GAIN: f32 = 0.09;
const SCHLIEREN_LEGEND_MAG_MAX: f32 = 12.0;

/// CPU mirror of `colormap_schlieren` for the qualitative |∇ρ| legend (low magnitude bright, high dark).
fn schlieren_knife(grad_x: f32, grad_mag: f32, is_light: bool) -> [f32; 3] {
    let knife_x = grad_x * SCHLIEREN_GRAD_GAIN;
    let mag_s = grad_mag * SCHLIEREN_GRAD_GAIN;
    if is_light {
        let knife =
            (0.925 + 0.11 * knife_x.tanh() - 0.82 * (1.0 - (-mag_s).exp())).clamp(0.04, 0.99);
        [knife, knife * 0.996, knife * 0.986]
    } else {
        let knife =
            (0.68 + 0.14 * knife_x.tanh() - 0.58 * (1.0 - (-mag_s).exp())).clamp(0.03, 0.96);
        [knife * 0.94, knife * 0.97, knife]
    }
}

fn sample_colorbar(view: ViewKind, mode: SolverMode, style: CanvasStyle, t: f32) -> Color32 {
    let is_light = style.is_light();
    let c = match (mode, view) {
        (SolverMode::Compressible, ViewKind::Velocity) => match style {
            CanvasStyle::Publication => bar_viridis(t),
            CanvasStyle::WindTunnel => bar_turbo(t),
            CanvasStyle::SoapFilm => bar_soap_irid(t),
            CanvasStyle::Thermal => bar_inferno(t),
            CanvasStyle::Darkroom => {
                let m = t * MACH_NORM_MAX;
                let c0 = mix3([0.03, 0.05, 0.11], [0.10, 0.56, 0.84], m / 0.85);
                let c1 = mix3(c0, [0.88, 0.96, 0.98], smoothstep(0.82, 1.02, m));
                let c2 = mix3(c1, [0.97, 0.54, 0.16], smoothstep(1.02, 1.65, m));
                mix3(c2, [0.99, 0.92, 0.55], smoothstep(1.65, MACH_NORM_MAX, m))
            }
        },
        (SolverMode::Compressible, ViewKind::Vorticity) => {
            schlieren_knife(0.0, t * SCHLIEREN_LEGEND_MAG_MAX, is_light)
        }
        (_, ViewKind::Velocity) => match style {
            CanvasStyle::Publication => bar_viridis(t),
            CanvasStyle::WindTunnel => bar_turbo(t),
            CanvasStyle::SoapFilm => bar_soap_irid(t),
            CanvasStyle::Thermal => bar_inferno(t),
            CanvasStyle::Darkroom => {
                let lo = mix3([0.03, 0.04, 0.07], [0.86, 0.17, 0.22], t * 1.8);
                mix3(lo, [0.98, 0.88, 0.30], smoothstep(0.48, 1.0, t))
            }
        },
        (_, ViewKind::Pressure | ViewKind::Vorticity | ViewKind::Temperature) => {
            bar_diverging_style(style, view, t * 2.0 - 1.0)
        }
        (_, ViewKind::Tracer) => [0.978, 0.974, 0.960],
    };
    rgb_u8(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schlieren_legend_matches_shader_formula_and_darkens_with_gradient() {
        let src = include_str!("../render/shaders/display_colormaps.wgsl");
        assert!(src.contains(
            "clamp(0.925 + 0.11 * tanh(knife_x) - 0.82 * (1.0 - exp(-mag_s)), 0.04, 0.99)"
        ));
        assert!(src.contains(
            "clamp(0.68 + 0.14 * tanh(knife_x) - 0.58 * (1.0 - exp(-mag_s)), 0.03, 0.96)"
        ));
        assert!(src.contains("let knife_x = gx * grad_gain;"));
        assert!(src.contains("let mag_s = length(vec2<f32>(gx, gy)) * grad_gain;"));
        assert!(
            include_str!("../render/shaders/display.wgsl")
                .contains("eval_schlieren_classic(sample_density_grad(uv), 0.09, is_light)")
        );
        assert_eq!(SCHLIEREN_GRAD_GAIN, 0.09);
        let display = crate::fluid::tracer_f16::display_shader(false);
        assert!(
            display
                .contains("max(max(abs(stats.min_temp), abs(stats.max_temp)), NORM_COMP_TEMP_MIN)")
        );
        assert!(display.contains("max(stats.max_speed, NORM_LOW_SPEED_MIN)"));
        assert!(display.contains("max(stats.max_pressure, NORM_PRESSURE_MIN)"));
        assert!(display.contains("max(stats.max_vort, NORM_LOW_VORT_MIN)"));
        assert!(display.contains("max(-stats.min_temp, NORM_LOW_TEMP_MIN)"));
        assert!(display.contains("max(stats.max_temp, NORM_LOW_TEMP_MIN)"));
        assert_eq!(schlieren_knife(0.0, 0.0, true)[0], 0.925);
        assert_eq!(schlieren_knife(0.0, 0.0, false)[2], 0.68);

        let low_light = sample_colorbar(
            ViewKind::Vorticity,
            SolverMode::Compressible,
            CanvasStyle::Publication,
            0.0,
        );
        let high_light = sample_colorbar(
            ViewKind::Vorticity,
            SolverMode::Compressible,
            CanvasStyle::Publication,
            1.0,
        );
        assert!(low_light.r() > 220 && high_light.r() < low_light.r().saturating_sub(100));

        let low_dark = sample_colorbar(
            ViewKind::Vorticity,
            SolverMode::Compressible,
            CanvasStyle::Darkroom,
            0.0,
        );
        let high_dark = sample_colorbar(
            ViewKind::Vorticity,
            SolverMode::Compressible,
            CanvasStyle::Darkroom,
            1.0,
        );
        assert!(low_dark.r() > 150 && high_dark.r() < low_dark.r().saturating_sub(60));

        let mut prev = 255u8;
        for step in 0..=10 {
            let c = sample_colorbar(
                ViewKind::Vorticity,
                SolverMode::Compressible,
                CanvasStyle::Publication,
                step as f32 / 10.0,
            );
            assert!(
                c.r() <= prev,
                "legend must darken monotonically with gradient magnitude"
            );
            prev = c.r();
        }
    }

    #[test]
    fn compressible_temperature_colorbar_uses_shader_norm_floor() {
        let stats = SimStats {
            min_temp: -0.05,
            max_temp: 0.08,
            ..Default::default()
        };
        let (min_lbl, mid_lbl, max_lbl, _) =
            colorbar_ticks(ViewKind::Temperature, SolverMode::Compressible, stats, 1.0);
        let t = crate::render::norm::COMP_TEMP_NORM_MIN;
        assert_eq!(min_lbl, format!("{:.0}", comp_temp_k(-t)));
        assert_eq!(mid_lbl, "293");
        assert_eq!(max_lbl, format!("{:.0} K", comp_temp_k(t)));
    }

    #[test]
    fn compressible_schlieren_labels_are_qualitative_magnitude() {
        let (min_lbl, mid_lbl, max_lbl, mark) = colorbar_ticks(
            ViewKind::Vorticity,
            SolverMode::Compressible,
            SimStats::default(),
            1.0,
        );
        assert_eq!(
            (min_lbl.as_str(), mid_lbl.as_str(), max_lbl.as_str()),
            ("low", "|∇ρ|", "high")
        );
        assert_eq!(mark, None);
    }
}
