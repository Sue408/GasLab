use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Margin, Rect, RichText, Sense, Stroke,
    StrokeKind, Ui, pos2, vec2,
};

use crate::config::{CanvasStyle, PivStyle, SimConfig, ToneMapKind};
use crate::render::bloom::MAX_HDR_DIM;
use crate::render::particles::TRAIL_RES;
use crate::render::radiance::MEDIA_DIM;
use crate::ui::icons::{self, Icon};
use crate::ui::state::{ColorScheme, SimAction, UiAction, UiState};
use crate::ui::theme::{Palette, font_semibold};
use crate::ui::widgets::{label_row, seg_btn, segmented_triple, slider_row, surface_card};

/// 4-layer Global Display & Visualization inspector:
/// 1. Workspace Theme  2. Cohesive Canvas Style (N-way full look)  3. Overlays & Optics  4. Post & Approximation
pub fn draw_display_contents(
    ui: &mut Ui,
    pal: Palette,
    sim: &SimConfig,
    ui_state: &UiState,
    actions: &mut Vec<UiAction>,
) {
    ui.spacing_mut().item_spacing.y = 10.0;

    // --- Layer 1: Workspace UI Chrome ---
    surface_card(
        ui,
        pal,
        "Workspace",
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

    // --- Layer 2: Cohesive Canvas Render Style (switches backdrop, smoke, colormaps & default lens holistically) ---
    surface_card(
        ui,
        pal,
        "Canvas Style",
        Some(sim.canvas_style.label()),
        |ui| {
            ui.spacing_mut().item_spacing.y = 5.0;
            for style in CanvasStyle::ALL {
                if draw_style_tile(ui, pal, style, sim.canvas_style == style)
                    && sim.canvas_style != style
                {
                    actions.push(UiAction::Sim(SimAction::SetCanvasStyle(style)));
                }
            }
            ui.add_space(2.0);
            ui.label(
                RichText::new(sim.canvas_style.description())
                    .size(11.0)
                    .color(pal.faint),
            );
        },
    );

    // --- Layer 3: Volumetric Lighting (2D GI) & Measurement Overlays ---
    let gi_badge = if sim.gi_enabled { "On" } else { "Off" };
    surface_card(ui, pal, "Volumetric Lighting", Some(gi_badge), |ui| {
        if let Some(v) = setting_toggle(
            ui,
            pal,
            "Enable 2D Radiance GI",
            "Fire-lit smoke scattering, obstacle penumbra shadows & self-shadowing.",
            sim.gi_enabled,
            true,
        ) {
            actions.push(UiAction::Sim(SimAction::SetGiEnabled(v)));
        }
        ui.label(
            RichText::new(format!(
                "GI media grid {MEDIA_DIM}×{MEDIA_DIM}; features thinner than 1/{MEDIA_DIM} are not resolved."
            ))
            .size(10.5)
            .color(pal.faint),
        );
        if sim.gi_enabled {
            let next_key = slider_row(
                ui,
                pal,
                "Chamber light",
                format!("{:.0}%", sim.gi_chamber_light * 100.0),
                sim.gi_chamber_light,
                0.0..=1.5,
            );
            if (next_key - sim.gi_chamber_light).abs() > 1e-4 {
                actions.push(UiAction::Sim(SimAction::SetGiChamberLight(next_key)));
            }
            let next_sh = slider_row(
                ui,
                pal,
                "Shadow depth",
                format!("{:.0}%", sim.gi_shadow_depth * 100.0),
                sim.gi_shadow_depth,
                0.0..=1.0,
            );
            if (next_sh - sim.gi_shadow_depth).abs() > 1e-4 {
                actions.push(UiAction::Sim(SimAction::SetGiShadowDepth(next_sh)));
            }
            let next_fire = slider_row(
                ui,
                pal,
                "Fire GI bounce",
                format!("{:.0}%", sim.gi_fire_gain * 100.0),
                sim.gi_fire_gain,
                0.0..=2.0,
            );
            if (next_fire - sim.gi_fire_gain).abs() > 1e-4 {
                actions.push(UiAction::Sim(SimAction::SetGiFireGain(next_fire)));
            }
        }
    });

    let lic_badge = if sim.lic_strength <= 0.005 {
        "Off".to_owned()
    } else {
        format!("{:.0}%", sim.lic_strength * 100.0)
    };
    surface_card(ui, pal, "Velocity LIC", Some(&lic_badge), |ui| {
        let next_lic = slider_row(
            ui,
            pal,
            "Oil-flow LIC",
            lic_badge.clone(),
            sim.lic_strength,
            0.0..=1.0,
        );
        if (next_lic - sim.lic_strength).abs() > 1e-4 {
            actions.push(UiAction::Sim(SimAction::SetLicStrength(next_lic)));
        }
        if sim.lic_strength > 0.005
            && let Some(v) = setting_toggle(
                ui,
                pal,
                "Overlay on all lenses",
                "Off = Velocity / Mach only; On = all diagnostic lenses.",
                sim.lic_all_views,
                true,
            )
        {
            actions.push(UiAction::Sim(SimAction::SetLicAllViews(v)));
        }
    });

    let piv_badge = if sim.piv_enabled {
        format!("{}K · {}", sim.piv_count_k, sim.piv_style.label())
    } else {
        "Off".to_owned()
    };
    surface_card(ui, pal, "PIV Particles", Some(&piv_badge), |ui| {
        if let Some(v) = setting_toggle(
            ui,
            pal,
            "Enable laser PIV overlay",
            "GPU tracer beads with trails & Stokes centrifugal inertia.",
            sim.piv_enabled,
            true,
        ) {
            actions.push(UiAction::Sim(SimAction::SetPivEnabled(v)));
        }
        if sim.piv_enabled {
            label_row(ui, pal, "Count (×1000)", &format!("{}K", sim.piv_count_k));
            if let Some(cnt) = segmented_triple(ui, pal, &[16, 64, 128], sim.piv_count_k) {
                actions.push(UiAction::Sim(SimAction::SetPivCountK(cnt)));
            }
            label_row(ui, pal, "Color style", sim.piv_style.label());
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let w3 = (ui.available_width() - 12.0) / 3.0;
                for st in PivStyle::ALL {
                    if seg_btn(ui, pal, st.label(), sim.piv_style == st, vec2(w3, 28.0))
                        && sim.piv_style != st
                    {
                        actions.push(UiAction::Sim(SimAction::SetPivStyle(st)));
                    }
                }
            });
            let next_trail = slider_row(
                ui,
                pal,
                "Trail length",
                format!("{:.0}%", sim.piv_trail * 100.0),
                sim.piv_trail,
                0.0..=1.0,
            );
            if (next_trail - sim.piv_trail).abs() > 1e-4 {
                actions.push(UiAction::Sim(SimAction::SetPivTrail(next_trail)));
            }
            let inertia_lbl = if sim.piv_inertia <= 0.01 {
                "Tracer (St≈0)".to_owned()
            } else {
                format!("{:.0}%", sim.piv_inertia * 100.0)
            };
            let next_in = slider_row(
                ui,
                pal,
                "Stokes inertia",
                inertia_lbl,
                sim.piv_inertia,
                0.0..=1.0,
            );
            if (next_in - sim.piv_inertia).abs() > 1e-4 {
                actions.push(UiAction::Sim(SimAction::SetPivInertia(next_in)));
            }
            ui.label(
                RichText::new(format!("Trail texture {TRAIL_RES}×{TRAIL_RES}."))
                    .size(10.5)
                    .color(pal.faint),
            );
        }
    });

    // --- Layer 4: Post-Process & Collapsible Performance Approximation ---
    surface_card(ui, pal, "Post-Process", None, |ui| {
        let next_refraction = slider_row(
            ui,
            pal,
            "2.5D refraction",
            format!("{:.0}%", sim.refraction_pct),
            sim.refraction_pct,
            0.0..=100.0,
        );
        if next_refraction != sim.refraction_pct {
            actions.push(UiAction::Sim(SimAction::SetRefractionPct(next_refraction)));
        }
        if sim.canvas_style.supports_bloom() {
            let next_bloom = slider_row(
                ui,
                pal,
                "Bloom",
                format!("{:.2}", sim.bloom),
                sim.bloom,
                0.0..=1.0,
            );
            if next_bloom != sim.bloom {
                actions.push(UiAction::Sim(SimAction::SetBloom(next_bloom)));
            }
        } else {
            ui.add_enabled_ui(false, |ui| {
                let _ = slider_row(
                    ui,
                    pal,
                    "Bloom",
                    format!("{:.2}", sim.bloom),
                    sim.bloom,
                    0.0..=1.0,
                );
            });
            ui.label(
                RichText::new("Bloom is not applied by the Publication canvas style.")
                    .size(11.0)
                    .color(pal.faint),
            );
        }
        ui.label(
            RichText::new(format!(
                "HDR/Bloom target is capped at {MAX_HDR_DIM}×{MAX_HDR_DIM} px."
            ))
            .size(11.0)
            .color(pal.faint),
        );
        label_row(ui, pal, "Tone mapping", sim.tone_map.label());
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let w3 = (ui.available_width() - 12.0) / 3.0;
            for mode in [ToneMapKind::Agx, ToneMapKind::Filmic, ToneMapKind::Linear] {
                if seg_btn(ui, pal, mode.label(), sim.tone_map == mode, vec2(w3, 28.0))
                    && sim.tone_map != mode
                {
                    actions.push(UiAction::Sim(SimAction::SetToneMap(mode)));
                }
            }
        });
    });

    draw_collapsible_approx(ui, pal, sim, ui_state, actions);
}

fn draw_style_tile(ui: &mut Ui, pal: Palette, style: CanvasStyle, active: bool) -> bool {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 30.0), Sense::click());
    let p = ui.painter();
    let fill = if active {
        pal.accent_soft
    } else if resp.hovered() {
        pal.hover
    } else {
        pal.pane_alt
    };
    let stroke_col = if active {
        pal.accent_stroke
    } else if resp.hovered() {
        pal.hairline_strong
    } else {
        pal.hairline
    };
    p.rect_filled(rect, CornerRadius::same(3), fill);
    p.rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(1.0, stroke_col),
        StrokeKind::Inside,
    );

    // Left: Style title + concise vibe tag
    p.text(
        pos2(rect.min.x + 10.0, rect.center().y),
        Align2::LEFT_CENTER,
        style.label(),
        if active {
            font_semibold(12.0)
        } else {
            FontId::proportional(12.0)
        },
        if active { pal.accent } else { pal.text },
    );

    // Right: 4-stop signature swatch pill
    let swatch_w = 56.0;
    let swatch_h = 12.0;
    let swatch_r = Rect::from_min_size(
        pos2(
            rect.max.x - 10.0 - swatch_w,
            rect.center().y - swatch_h * 0.5,
        ),
        vec2(swatch_w, swatch_h),
    );
    let stops = style.swatch_stops();
    let seg_w = swatch_w / stops.len() as f32;
    for (i, [r, g, b]) in stops.into_iter().enumerate() {
        let seg = Rect::from_min_size(
            pos2(swatch_r.min.x + i as f32 * seg_w, swatch_r.min.y),
            vec2(seg_w + 0.5, swatch_h),
        );
        let cr = match i {
            0 => CornerRadius {
                nw: 3,
                sw: 3,
                ne: 0,
                se: 0,
            },
            3 => CornerRadius {
                nw: 0,
                sw: 0,
                ne: 3,
                se: 3,
            },
            _ => CornerRadius::ZERO,
        };
        p.rect_filled(seg, cr, Color32::from_rgb(r, g, b));
    }
    p.rect_stroke(
        swatch_r,
        CornerRadius::same(3),
        Stroke::new(1.0, pal.hairline_strong),
        StrokeKind::Outside,
    );

    resp.clicked()
}

fn draw_collapsible_approx(
    ui: &mut Ui,
    pal: Palette,
    sim: &SimConfig,
    ui_state: &UiState,
    actions: &mut Vec<UiAction>,
) {
    let active = u32::from(sim.approx_tracer_single_pass)
        + u32::from(sim.approx_tracer_once_per_frame)
        + u32::from(sim.approx_hdr_half_res)
        + u32::from(sim.approx_visual_f16);
    let badge = if active == 0 {
        "All off".to_owned()
    } else {
        format!("{active} active")
    };

    Frame::NONE
        .inner_margin(Margin {
            left: 2,
            right: 2,
            top: 4,
            bottom: 8,
        })
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            let (sep, _) = ui.allocate_exact_size(vec2(ui.available_width(), 2.0), Sense::hover());
            ui.painter().line_segment(
                [
                    pos2(sep.min.x, sep.min.y + 0.5),
                    pos2(sep.max.x, sep.min.y + 0.5),
                ],
                Stroke::new(1.0, pal.hairline),
            );
            let (hdr_r, hdr_resp) =
                ui.allocate_exact_size(vec2(ui.available_width(), 20.0), Sense::click());
            let p = ui.painter();
            p.text(
                pos2(hdr_r.min.x, hdr_r.center().y),
                Align2::LEFT_CENTER,
                "APPROXIMATION",
                font_semibold(10.5),
                if hdr_resp.hovered() {
                    pal.text
                } else {
                    pal.faint
                },
            );
            p.text(
                pos2(hdr_r.max.x - 18.0, hdr_r.center().y),
                Align2::RIGHT_CENTER,
                badge,
                FontId::monospace(11.0),
                pal.faint,
            );
            let chev = if ui_state.approx_open {
                Icon::ChevronUp
            } else {
                Icon::ChevronDown
            };
            icons::paint_icon(
                p,
                pos2(hdr_r.max.x - 7.0, hdr_r.center().y),
                13.0,
                chev,
                pal.muted,
            );
            if hdr_resp.clicked() {
                actions.push(UiAction::ToggleApproxSection);
            }

            if ui_state.approx_open {
                if let Some(v) = setting_toggle(
                    ui,
                    pal,
                    "Single-pass tracer",
                    "Replaces 3-pass BFECC smoke advection with one visual pass.",
                    sim.approx_tracer_single_pass,
                    true,
                ) {
                    actions.push(UiAction::Sim(SimAction::SetApproxTracerSinglePass(v)));
                }
                if let Some(v) = setting_toggle(
                    ui,
                    pal,
                    "Tracer once per frame",
                    "Updates visual smoke only on the final substep of a frame.",
                    sim.approx_tracer_once_per_frame,
                    true,
                ) {
                    actions.push(UiAction::Sim(SimAction::SetApproxTracerOncePerFrame(v)));
                }
                if let Some(v) = setting_toggle(
                    ui,
                    pal,
                    "Half-res HDR bloom",
                    "Renders HDR/bloom at half resolution and upsamples for display.",
                    sim.approx_hdr_half_res,
                    true,
                ) {
                    actions.push(UiAction::Sim(SimAction::SetApproxHdrHalfRes(v)));
                }
                let f16_desc = if ui_state.f16_available {
                    "Stores the passive visual smoke tracer in f16 buffers."
                } else {
                    "Unavailable: device does not support shader-f16 storage."
                };
                if let Some(v) = setting_toggle(
                    ui,
                    pal,
                    "f16 scalar storage",
                    f16_desc,
                    sim.approx_visual_f16,
                    ui_state.f16_available,
                ) {
                    actions.push(UiAction::Sim(SimAction::SetApproxVisualF16(v)));
                }
                ui.label(
                    RichText::new("Visual only. Physics grid and timing are unchanged.")
                        .size(11.0)
                        .color(pal.faint),
                );
            }
        });
}

fn setting_toggle(
    ui: &mut Ui,
    pal: Palette,
    label: &str,
    description: &str,
    value: bool,
    enabled: bool,
) -> Option<bool> {
    let mut toggled = None;
    let row_w = ui.available_width();
    let ctrl_w = if enabled { 54.0 } else { 74.0 };
    let text_w = (row_w - ctrl_w - 10.0).max(80.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        ui.allocate_ui_with_layout(
            vec2(text_w, 0.0),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                ui.set_width(text_w);
                ui.add(
                    egui::Label::new(RichText::new(label).size(12.0).color(pal.text))
                        .wrap_mode(egui::TextWrapMode::Wrap),
                );
                ui.add(
                    egui::Label::new(RichText::new(description).size(10.5).color(pal.faint))
                        .wrap_mode(egui::TextWrapMode::Wrap),
                );
            },
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if enabled {
                let lbl = if value { "On" } else { "Off" };
                if seg_btn(ui, pal, lbl, value, vec2(50.0, 24.0)) {
                    toggled = Some(!value);
                }
            } else {
                ui.label(RichText::new("Unavailable").size(11.0).color(pal.faint));
            }
        });
    });
    toggled
}
