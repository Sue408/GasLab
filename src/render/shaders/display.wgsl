// Prepended at runtime with SOLID_SDF_WGSL and display_colormaps.wgsl.
struct PanelUniform {
    rect_px: vec4<f32>,      // x, y, w, h in physical pixels
    grid_dims: vec2<u32>,    // vel_n, tracer_n
    corner_radius_px: f32,
    view_mode: u32,          // 0=Tracer, 1=Velocity, 2=Pressure, 3=Vorticity, 4=Temperature
    pointer_uv: vec2<f32>,   // [0,1]^2 in sim domain, negative when outside
    brush_radius_uv: f32,
    refraction: f32,         // 0..1 2.5D pseudo-refraction strength
    accent_rgb: vec3<f32>,
    // bit0=LMB, bit1=RMB, bit2=is_main, bits3..4=tone_map, bit5=bc_tool, bit6=hide_brush,
    // bit7=compressible, bit8=chamber_light, bit9=hdr_half, bit10=tracer_f16, bit11=clean_view
    flags: u32,
    bloom: f32,              // 0..1 HDR bloom intensity
    time_sec: f32,           // simulation time for animated LIC
    lic_strength: f32,       // 0..1 animated LIC oil-flow texture intensity
    // bits 0..2 = CanvasStyle (0=Darkroom, 1=Publication, 2=WindTunnel, 3=SoapFilm, 4=Thermal)
    // bit 8 = lic_all_views
    optics_mode: u32,
};

struct BoundaryUniform {
    flags: u32,
    hover_meta: u32,
    selected_meta: u32,
    _pad: u32,
    overlay_ranges: vec4<f32>,
    bins: array<vec4<f32>, 64>,
};

struct SimStats {
    max_speed: f32,
    max_pressure: f32,
    mean_p: f32,
    max_vort: f32,
    min_temp: f32,
    max_temp: f32,
    max_smoke: f32,
    probe_valid: f32,
    probe_u: f32,
    probe_v: f32,
    probe_p: f32,
    probe_vort: f32,
    probe_temp: f32,
    probe_aux1: f32,
    probe_aux2: f32,
    probe_solid: f32,
    euler_rho_clamps: f32,
    euler_pressure_clamps: f32,
    euler_velocity_clamps: f32,
    max_velocity: f32,
    pressure_min: f32,
    pressure_max: f32,
};

@group(0) @binding(0) var<uniform> panel: PanelUniform;

@group(1) @binding(0) var<storage, read> u_field: array<f32>;
@group(1) @binding(1) var<storage, read> v_field: array<f32>;
@group(1) @binding(2) var<storage, read> p_field: array<f32>;
@group(1) @binding(3) var<storage, read> omega_field: array<f32>;
@group(1) @binding(4) var<storage, read> temp_field: array<vec4<f32>>;
// __TRACER_DISPLAY_DECL__
@group(1) @binding(6) var<storage, read> stats: SimStats;
@group(1) @binding(7) var<storage, read> solid_fraction: array<f32>;
@group(1) @binding(8) var<uniform> solid_cfg: SolidUniform;
@group(1) @binding(9) var<uniform> bc: BoundaryUniform;

struct GiDisplayUniform {
    enabled: f32,
    chamber_light: f32,
    shadow_depth: f32,
    fire_gi: f32,
};

@group(2) @binding(0) var bloom_tex: texture_2d<f32>;
@group(2) @binding(1) var bloom_sampler: sampler;
@group(2) @binding(2) var hdr_tex: texture_2d<f32>;

@group(3) @binding(0) var gi_tex: texture_2d<f32>;
@group(3) @binding(1) var gi_sampler: sampler;
@group(3) @binding(2) var<uniform> gi_cfg: GiDisplayUniform;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) full_uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.full_uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

fn sample_vel(uv: vec2<f32>) -> vec2<f32> {
    let n = panel.grid_dims.x;
    let fn_ = f32(n);
    let ux = clamp(uv.x * fn_, 0.0, fn_);
    let uy = clamp(uv.y * fn_ - 0.5, 0.0, fn_ - 1.0);
    let ui0 = u32(floor(ux)); let uj0 = u32(floor(uy));
    let ui1 = min(ui0 + 1u, n); let uj1 = min(uj0 + 1u, n - 1u);
    let us = n + 1u;
    let u_val = mix(mix(u_field[uj0 * us + ui0], u_field[uj0 * us + ui1], ux - f32(ui0)), mix(u_field[uj1 * us + ui0], u_field[uj1 * us + ui1], ux - f32(ui0)), uy - f32(uj0));

    let vx = clamp(uv.x * fn_ - 0.5, 0.0, fn_ - 1.0);
    let vy = clamp(uv.y * fn_, 0.0, fn_);
    let vi0 = u32(floor(vx)); let vj0 = u32(floor(vy));
    let vi1 = min(vi0 + 1u, n - 1u); let vj1 = min(vj0 + 1u, n);
    let v_val = mix(mix(v_field[vj0 * n + vi0], v_field[vj0 * n + vi1], vx - f32(vi0)), mix(v_field[vj1 * n + vi0], v_field[vj1 * n + vi1], vx - f32(vi0)), vy - f32(vj0));
    return vec2<f32>(u_val, v_val);
}

struct BilinearCell { idx00: u32, idx10: u32, idx01: u32, idx11: u32, tx: f32, ty: f32 };

fn bilinear_cell(uv: vec2<f32>, n: u32) -> BilinearCell {
    let fx = clamp(uv.x * f32(n) - 0.5, 0.0, f32(n - 1u));
    let fy = clamp(uv.y * f32(n) - 0.5, 0.0, f32(n - 1u));
    let i0 = u32(floor(fx));
    let j0 = u32(floor(fy));
    let i1 = min(i0 + 1u, n - 1u);
    let j1 = min(j0 + 1u, n - 1u);
    return BilinearCell(j0 * n + i0, j0 * n + i1, j1 * n + i0, j1 * n + i1, fx - f32(i0), fy - f32(j0));
}

fn sample_cell_p(uv: vec2<f32>) -> f32 {
    let b = bilinear_cell(uv, panel.grid_dims.x);
    return mix(mix(p_field[b.idx00], p_field[b.idx10], b.tx), mix(p_field[b.idx01], p_field[b.idx11], b.tx), b.ty);
}

fn sample_cell_omega(uv: vec2<f32>) -> f32 {
    let b = bilinear_cell(uv, panel.grid_dims.x);
    return mix(mix(omega_field[b.idx00], omega_field[b.idx10], b.tx), mix(omega_field[b.idx01], omega_field[b.idx11], b.tx), b.ty);
}

fn sample_cell_thermal(uv: vec2<f32>) -> vec4<f32> {
    let b = bilinear_cell(uv, panel.grid_dims.x);
    return mix(mix(temp_field[b.idx00], temp_field[b.idx10], b.tx), mix(temp_field[b.idx01], temp_field[b.idx11], b.tx), b.ty);
}

fn sample_tracer(uv: vec2<f32>) -> vec4<f32> {
    let b = bilinear_cell(uv, panel.grid_dims.y);
    return mix(mix(tr_display_load(b.idx00), tr_display_load(b.idx10), b.tx), mix(tr_display_load(b.idx01), tr_display_load(b.idx11), b.tx), b.ty);
}

fn sample_solid(uv: vec2<f32>) -> f32 {
    let b = bilinear_cell(uv, panel.grid_dims.x);
    return mix(mix(solid_fraction[b.idx00], solid_fraction[b.idx10], b.tx), mix(solid_fraction[b.idx01], solid_fraction[b.idx11], b.tx), b.ty);
}

fn sample_density_grad(uv: vec2<f32>) -> vec2<f32> {
    let eps = 1.0 / f32(panel.grid_dims.x);
    let rl = sample_cell_thermal(vec2<f32>(max(uv.x - eps, 0.0), uv.y)).y;
    let rr = sample_cell_thermal(vec2<f32>(min(uv.x + eps, 1.0), uv.y)).y;
    let ru = sample_cell_thermal(vec2<f32>(uv.x, max(uv.y - eps, 0.0))).y;
    let rd = sample_cell_thermal(vec2<f32>(uv.x, min(uv.y + eps, 1.0))).y;
    return vec2<f32>(rr - rl, rd - ru) / (2.0 * eps);
}

fn eval_animated_lic(uv: vec2<f32>) -> vec2<f32> {
    let v0 = sample_vel(uv);
    let spd0 = length(v0);
    let speed_norm = clamp(spd0 / max(stats.max_velocity, 0.20), 0.0, 1.0);
    let speed_mask = smoothstep(0.02, 0.16, speed_norm);
    if speed_mask <= 0.001 {
        return vec2<f32>(0.5, 0.0);
    }

    let step_len = 0.90 / max(panel.rect_px.z, 320.0);
    var sum_v = lic_fine_noise(uv);
    var sum_w = 1.0;

    var pf = uv;
    var pb = uv;
    for (var s = 1; s <= 9; s += 1) {
        let sf = f32(s);
        let hann = 0.5 + 0.5 * cos(sf * 0.314159);
        let wave_f = 1.0 + 0.26 * sin(sf * 0.62 - panel.time_sec * 4.2);
        let wave_b = 1.0 + 0.26 * sin(-sf * 0.62 - panel.time_sec * 4.2);

        let vf = sample_vel(pf);
        let lf = length(vf);
        if lf > 1e-4 {
            pf = clamp(pf + (vf / lf) * step_len, vec2<f32>(0.0), vec2<f32>(1.0));
        }
        let wf = hann * wave_f;
        sum_v += lic_fine_noise(pf) * wf;
        sum_w += wf;

        let vb = sample_vel(pb);
        let lb = length(vb);
        if lb > 1e-4 {
            pb = clamp(pb - (vb / lb) * step_len, vec2<f32>(0.0), vec2<f32>(1.0));
        }
        let wb = hann * wave_b;
        sum_v += lic_fine_noise(pb) * wb;
        sum_w += wb;
    }
    return vec2<f32>(sum_v / max(sum_w, 1e-4), speed_mask);
}

fn eval_shape_sdf_grad(uv: vec2<f32>, s: ShapeGpu) -> vec2<f32> {
    let e = 0.0022;
    let dx = shape_sdf(uv + vec2<f32>(e, 0.0), s) - shape_sdf(uv - vec2<f32>(e, 0.0), s);
    let dy = shape_sdf(uv + vec2<f32>(0.0, e), s) - shape_sdf(uv - vec2<f32>(0.0, e), s);
    let g = vec2<f32>(dx, dy);
    let len = length(g);
    return select(vec2<f32>(0.0, -1.0), g / len, len > 1e-5);
}

fn overlay_solids(base_col: vec3<f32>, uv: vec2<f32>, px_uv: f32, is_main: bool, style_id: u32, clean_view: bool) -> vec3<f32> {
    let is_light = style_id == 1u;
    let gi_on = gi_cfg.enabled > 0.5 && panel.view_mode == 0u;
    var col = base_col;
    let has_shapes = solid_cfg.shape_count > 0u;
    if has_shapes {
        var min_d = 1e6;
        var sel_d = 1e6;
        var best_idx = 0u;
        let count = min(solid_cfg.shape_count, 64u);
        for (var k = 0u; k < count; k += 1u) {
            let s = solid_cfg.shapes[k];
            let d = shape_sdf(uv, s);
            if d < min_d {
                min_d = d;
                best_idx = k;
            }
            if (s.kind_flags.y & 1u) != 0u {
                sel_d = min(sel_d, d);
            }
        }

        // Grounding contact ambient occlusion right outside each obstacle on Tracer view
        if gi_on && min_d > 0.0 && min_d < 0.055 {
            let ao = 1.0 - exp(-min_d * 52.0) * (select(0.42, 0.16, is_light) * gi_cfg.shadow_depth);
            col *= ao;
        }

        let s_val = clamp(sample_solid(uv), 0.0, 1.0);
        if s_val > 0.01 {
            let n2 = eval_shape_sdf_grad(uv, solid_cfg.shapes[best_idx]);
            let depth = max(-min_d, 0.0);
            let bevel_w = 0.020;
            let edge_slope = 1.0 - smoothstep(0.0, bevel_w, depth);
            let n3 = normalize(vec3<f32>(n2 * (edge_slope * 0.88), 1.0 - 0.36 * edge_slope));
            let key3 = normalize(vec3<f32>(-0.42, -0.78, 0.46));
            let ndl = clamp(dot(n3, key3), 0.0, 1.0);
            let half3 = normalize(key3 + vec3<f32>(0.0, 0.0, 1.0));
            let spec = pow(max(dot(n3, half3), 0.0), 26.0) * (0.14 + 0.52 * edge_slope);
            // Subtle dome curvature across the flat face so cylinders & blocks feel machined
            let face_shade = mix(0.76, 1.18, clamp(0.5 + dot(n2, key3.xy) * 0.35 + (1.0 - edge_slope) * 0.12, 0.0, 1.0));
            let light_mul = select(
                face_shade * mix(0.68, 1.24, 0.25 + 0.75 * ndl),
                face_shade * mix(0.50, 1.38, 0.20 + 0.80 * ndl),
                gi_on,
            );

            var base_albedo = vec3<f32>(0.095, 0.130, 0.180);
            var rim_col = vec3<f32>(0.48, 0.62, 0.74);
            switch style_id {
                case 1u: {
                    base_albedo = vec3<f32>(0.165, 0.175, 0.195);
                    rim_col = vec3<f32>(0.04, 0.05, 0.07);
                }
                case 2u: {
                    base_albedo = vec3<f32>(0.145, 0.168, 0.200);
                    rim_col = vec3<f32>(0.62, 0.70, 0.80);
                }
                case 3u: {
                    base_albedo = vec3<f32>(0.052, 0.064, 0.085);
                    rim_col = vec3<f32>(0.46, 0.72, 0.80);
                }
                case 4u: {
                    base_albedo = vec3<f32>(0.092, 0.078, 0.088);
                    rim_col = vec3<f32>(0.68, 0.44, 0.28);
                }
                default: {}
            }

            var fill = base_albedo * light_mul;
            if !is_light {
                let spec_gain = select(0.18, 0.28 + 0.35 * gi_cfg.chamber_light, gi_on);
                fill += vec3<f32>(0.68, 0.82, 0.96) * (spec * spec_gain);
                // Warm fire / indirect GI bounce reflecting off the chamfered metal rim
                if gi_on {
                    let edge_uv = clamp(uv + n2 * 0.015, vec2<f32>(0.0), vec2<f32>(1.0));
                    let gi_edge = textureSampleLevel(gi_tex, gi_sampler, edge_uv, 0.0).rgb;
                    fill += gi_edge * ((0.14 + 0.72 * edge_slope) * gi_cfg.fire_gi);
                }
            } else if gi_on {
                fill += vec3<f32>(0.32, 0.34, 0.38) * (spec * 0.22);
            }
            fill = clamp(fill, vec3<f32>(0.0), vec3<f32>(1.0));

            let fill_alpha = smoothstep(0.02, 0.92, s_val) * select(0.94, 0.96, is_light);
            col = mix(col, fill, fill_alpha);

            let rim = 1.0 - smoothstep(px_uv * 0.7, px_uv * 2.0, abs(min_d));
            let rim_vis = smoothstep(0.05, 0.65, s_val);
            let directional_rim = select(
                rim_col,
                rim_col * mix(0.55, 1.45, clamp(dot(n2, key3.xy) * 0.5 + 0.5, 0.0, 1.0)),
                gi_on && !is_light,
            );
            col = mix(col, clamp(directional_rim, vec3<f32>(0.0), vec3<f32>(1.0)), rim * rim_vis * select(0.78, 0.88, is_light));
            if is_main && !clean_view && sel_d < 1e5 {
                let sel_rim = 1.0 - smoothstep(px_uv * 0.9, px_uv * 2.6, abs(sel_d));
                let sel_col = select(vec3<f32>(0.97, 0.98, 1.0), vec3<f32>(0.06, 0.56, 0.52), is_light);
                col = mix(col, sel_col, sel_rim * 0.95);
            }
        }
    }

    if is_main && solid_cfg.preview.kind_flags.x != 0u {
        let d = shape_sdf(uv, solid_cfg.preview);
        let inside = 1.0 - smoothstep(-px_uv, px_uv, d);
        let outline = 1.0 - smoothstep(px_uv * 0.7, px_uv * 2.1, abs(d));
        let preview_col = select(vec3<f32>(0.965, 0.741, 0.310), vec3<f32>(0.76, 0.38, 0.04), is_light);
        col = mix(col, preview_col, inside * 0.16);
        col = mix(col, preview_col, outline * 0.92);
    }
    return col;
}

struct RefractSample {
    normal: vec3<f32>,
    bg_uv: vec2<f32>,
    smoke_uv: vec2<f32>,
};

fn compute_refraction(uv: vec2<f32>, refract_amt: f32) -> RefractSample {
    if refract_amt <= 0.001 {
        return RefractSample(vec3<f32>(0.0, 0.0, 1.0), uv, uv);
    }
    let eps_s = 1.5 / f32(panel.grid_dims.y);
    let sx_r = sample_tracer(uv + vec2<f32>(eps_s, 0.0)).w;
    let sx_l = sample_tracer(uv - vec2<f32>(eps_s, 0.0)).w;
    let sy_d = sample_tracer(uv + vec2<f32>(0.0, eps_s)).w;
    let sy_u = sample_tracer(uv - vec2<f32>(0.0, eps_s)).w;
    let grad_s = vec2<f32>(sx_r - sx_l, sy_d - sy_u) * 3.0;

    let eps_t = 1.5 / f32(panel.grid_dims.x);
    let th_r = sample_cell_thermal(uv + vec2<f32>(eps_t, 0.0));
    let th_l = sample_cell_thermal(uv - vec2<f32>(eps_t, 0.0));
    let th_d = sample_cell_thermal(uv + vec2<f32>(0.0, eps_t));
    let th_u = sample_cell_thermal(uv - vec2<f32>(0.0, eps_t));
    let grad_t = vec2<f32>(
        (th_r.x - th_l.x) + (th_r.y - th_l.y) * 0.35,
        (th_d.x - th_u.x) + (th_d.y - th_u.y) * 0.35,
    ) * 0.95;

    let grad = (grad_s + grad_t) * (1.25 * refract_amt);
    let normal = normalize(vec3<f32>(-grad.x, -grad.y, 1.0));
    let bg_uv = clamp(uv + normal.xy * (0.038 * refract_amt), vec2<f32>(0.0), vec2<f32>(1.0));
    let heat_shift = clamp(-grad_t * (0.014 * refract_amt), vec2<f32>(-0.022), vec2<f32>(0.022));
    let smoke_uv = clamp(uv + heat_shift, vec2<f32>(0.0), vec2<f32>(1.0));
    return RefractSample(normal, bg_uv, smoke_uv);
}

// Full-resolution 4-tap local smoke self-shadow march along the key light vector.
fn sample_local_smoke_vis(uv: vec2<f32>, key_2d: vec2<f32>, shadow_depth: f32) -> f32 {
    let s1 = max(sample_tracer(clamp(uv + key_2d * 0.0045, vec2<f32>(0.0), vec2<f32>(1.0))).w, 0.0);
    let s2 = max(sample_tracer(clamp(uv + key_2d * 0.0110, vec2<f32>(0.0), vec2<f32>(1.0))).w, 0.0);
    let s3 = max(sample_tracer(clamp(uv + key_2d * 0.0220, vec2<f32>(0.0), vec2<f32>(1.0))).w, 0.0);
    let s4 = max(sample_tracer(clamp(uv + key_2d * 0.0380, vec2<f32>(0.0), vec2<f32>(1.0))).w, 0.0);
    let tau = (s1 * 0.28 + s2 * 0.36 + s3 * 0.44 + s4 * 0.52) * (0.95 + 3.10 * shadow_depth);
    return exp(-tau);
}

fn eval_supersonic_plume_hdr(t_rel: f32, rho_delta: f32, mach: f32, packed_fb: f32) -> vec3<f32> {
    var out = vec3<f32>(0.0);
    let rho = max(1.0 + rho_delta, 0.03);
    let p_rel = rho * max(1.0 + t_rel, 0.01);
    // Physical optical depth / emissivity scales with gas density: rarefied waste gas (rho ~ 0.1)
    // stays transparent instead of washing out the chamber in white fog.
    let rho_w = smoothstep(0.24, 0.95, rho);
    // 1. Translucent electric-blue / violet CH* cone in hot supersonic expansion zones.
    let plume_blue = smoothstep(0.65, 2.20, t_rel) * smoothstep(0.45, 1.55, mach) * smoothstep(0.22, 0.85, rho);
    out += vec3<f32>(0.16, 0.46, 1.55) * (plume_blue * 0.95);
    // 2. Incandescent blackbody radiation peaking sharply at compressed Mach shock diamonds & combustor core.
    let hot = smoothstep(1.30, 5.20, t_rel);
    if hot > 1e-4 && rho_w > 1e-4 {
        let low = mix(vec3<f32>(1.10, 0.20, 0.03), vec3<f32>(2.45, 0.96, 0.12), clamp(hot * 1.85, 0.0, 1.0));
        let mid = mix(low, vec3<f32>(3.45, 2.35, 0.68), smoothstep(0.32, 0.78, hot));
        let white_core = mix(mid, vec3<f32>(4.60, 4.35, 4.05), smoothstep(0.70, 1.0, hot));
        let p_boost = smoothstep(0.85, 2.50, p_rel);
        let disk_vis = hot * hot * rho_w * mix(0.22, 1.45, p_boost);
        out += white_core * disk_vis;
    }
    // 3. Active exothermic detonation / combustion front (electric blue-white tip + blazing flame core).
    let burn = max(packed_fb, 0.0);
    if burn > 0.02 {
        let rxn_w = smoothstep(0.15, 0.65, rho);
        let rxn = eval_fire_hdr(burn * 1.15);
        let ch_tip = vec3<f32>(0.45, 0.85, 2.20) * (smoothstep(0.15, 1.6, burn) * 0.55);
        out += (rxn + ch_tip) * rxn_w;
    }
    return out;
}

fn eval_tracer_hdr(uv: vec2<f32>, is_main: bool) -> vec3<f32> {
    let refract_amt = select(0.0, clamp(panel.refraction, 0.0, 1.0), is_main);
    let rf = compute_refraction(uv, refract_amt);
    let tr = sample_tracer(rf.smoke_uv);
    let smoke = max(tr.w, 0.0);
    let style_id = panel.optics_mode & 7u;
    let is_comp = (panel.flags & 128u) != 0u;
    let gi_on = gi_cfg.enabled > 0.5;
    let gi = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), textureSampleLevel(gi_tex, gi_sampler, uv, 0.0), gi_on);
    let key_2d = normalize(vec2<f32>(-0.47, -0.88));

    if style_id == 3u {
        let vort_norm = clamp(abs(sample_cell_omega(uv)) / max(stats.max_vort, 2.0), 0.0, 1.5);
        let dg = select(vec2<f32>(0.0), sample_density_grad(uv), is_comp);
        let th = select(sample_cell_thermal(uv), vec4<f32>(0.0), is_comp);
        return eval_soap_film_hdr(
            rf.bg_uv,
            smoke,
            vort_norm,
            rf.normal,
            refract_amt,
            is_comp,
            dg,
            th.y,
            th.z,
            gi,
            gi_on,
            gi_cfg.shadow_depth,
            gi_cfg.fire_gi,
        );
    }

    var bg_lin = eval_style_chamber_bg_linear(rf.bg_uv, style_id);
    if gi_on {
        // Subtle 3D floor drop-shadow cast by elevated smoke plumes onto the chamber grid
        let s_drop = max(sample_tracer(clamp(uv + key_2d * 0.017, vec2<f32>(0.0), vec2<f32>(1.0))).w, 0.0);
        let drop_mul = 1.0 - (1.0 - exp(-1.8 * s_drop)) * (0.42 * gi_cfg.shadow_depth);
        let bg_shadow = mix(1.0, mix(0.22, 1.20, gi.a), gi_cfg.shadow_depth * 0.92) * drop_mul;
        let shaft = vec3<f32>(0.012, 0.020, 0.030) * (gi.a * drop_mul * gi_cfg.chamber_light * (1.0 - 0.55 * uv.y));
        bg_lin = bg_lin * bg_shadow + shaft + gi.rgb * (0.16 * gi_cfg.fire_gi);
    }
    var hdr = bg_lin;

    if smoke > 1e-4 {
        let inv_s = 1.0 / max(smoke, 1e-4);
        let lab = vec3<f32>(
            clamp(tr.x * inv_s, 0.0, 1.0),
            clamp(tr.y * inv_s, -0.40, 0.40),
            clamp(tr.z * inv_s, -0.40, 0.40),
        );
        let base_lin = max(oklab_to_linear_srgb(lab), vec3<f32>(0.0));
        let key_dir = normalize(vec3<f32>(-0.42, -0.68, 0.60));
        let ndl = clamp(dot(rf.normal, key_dir) * 0.5 + 0.5, 0.0, 1.0);
        let wrap_shade = mix(1.0, 0.58 + 0.68 * ndl, max(refract_amt, select(0.0, 0.55, gi_on)));
        let core_ao = 1.0 - 0.18 * smoothstep(0.65, 1.5, smoke);
        let fresnel = pow(1.0 - clamp(rf.normal.z, 0.0, 1.0), 2.2) * max(refract_amt, select(0.0, 0.45, gi_on));
        let half_v = normalize(key_dir + vec3<f32>(0.0, 0.0, 1.0));
        let spec = pow(max(dot(rf.normal, half_v), 0.0), 22.0) * 0.24 * refract_amt;
        let style_gain = select(1.12, 1.02, style_id == 2u);
        var smoke_lit = base_lin * (wrap_shade * core_ao * style_gain)
            + (base_lin * 0.5 + vec3<f32>(0.5)) * (fresnel * 0.28 + spec);
        if gi_on {
            // High-res 4-tap micro self-shadowing + macro Radiance Cascades shadow
            let local_vis = sample_local_smoke_vis(rf.smoke_uv, key_2d, gi_cfg.shadow_depth);
            let total_vis = gi.a * mix(1.0, local_vis, 0.88);
            // Warm spotlight crest vs cool-indigo volumetric shadow belly
            let lit_tint = vec3<f32>(1.18, 1.15, 1.09) * (0.72 + 0.48 * gi_cfg.chamber_light);
            let shadow_tint = vec3<f32>(0.18, 0.24, 0.36);
            let vol_shade = mix(vec3<f32>(1.0), mix(shadow_tint, lit_tint, total_vis), gi_cfg.shadow_depth);
            // Beer-Powder silver-lining rim on sunward wisps
            let sun_edge = pow(clamp(dot(rf.normal.xy, key_2d), 0.0, 1.0), 1.4);
            let powder = (1.0 - exp(-2.8 * smoke)) * total_vis * sun_edge * (0.48 * gi_cfg.chamber_light);
            let scatter_albedo = base_lin * 0.72 + vec3<f32>(0.28);
            let scatter_w = 0.38 + 0.62 * (1.0 - exp(-2.4 * smoke));
            smoke_lit = smoke_lit * vol_shade
                + (base_lin * 0.65 + vec3<f32>(0.35)) * powder
                + scatter_albedo * gi.rgb * (1.15 * gi_cfg.fire_gi * scatter_w);
        }
        let density_k = select(2.4, 2.75, style_id == 2u);
        hdr = mix(bg_lin, smoke_lit, 1.0 - exp(-density_k * smoke));
    }

    if is_comp {
        let g = sample_density_grad(uv);
        let sch = 1.0 - exp(-length(g) * 0.065);
        let th = sample_cell_thermal(uv);
        let unburned = max(-th.w, 0.0);
        if unburned > 0.005 {
            hdr = mix(hdr, vec3<f32>(0.10, 0.44, 0.76), (1.0 - exp(-1.2 * unburned)) * 0.18);
        }
        hdr = max(hdr, vec3<f32>(0.012, 0.018, 0.028)) + vec3<f32>(0.50, 0.68, 0.90) * (sch * 0.22);
        let plume = eval_supersonic_plume_hdr(th.x, th.y, th.z, th.w);
        let fire_boost = select(1.0, 1.25, style_id == 4u);
        hdr += plume * (fire_boost * exp(-0.40 * smoke));
    } else {
        let th = sample_cell_thermal(uv);
        if th.y > 0.005 {
            hdr = mix(hdr, vec3<f32>(0.12, 0.42, 0.72), (1.0 - exp(-1.1 * th.y)) * 0.15);
        }
        if th.z > 0.02 {
            let fire_boost = select(1.0, 1.25, style_id == 4u);
            hdr += eval_fire_hdr(th.z) * (fire_boost * exp(-0.55 * smoke));
        }
    }
    return hdr;
}

fn eval_tracer(uv: vec2<f32>, is_main: bool, tone_mode: u32, style_id: u32) -> vec3<f32> {
    if style_id == 1u {
        let refract_amt = select(0.0, clamp(panel.refraction, 0.0, 1.0), is_main);
        let rf = compute_refraction(uv, refract_amt);
        let tr = sample_tracer(rf.smoke_uv);
        let smoke = max(tr.w, 0.0);
        var base_lin = vec3<f32>(0.0);
        if smoke > 1e-4 {
            let inv_s = 1.0 / max(smoke, 1e-4);
            let lab = vec3<f32>(
                clamp(tr.x * inv_s, 0.0, 1.0),
                clamp(tr.y * inv_s, -0.40, 0.40),
                clamp(tr.z * inv_s, -0.40, 0.40),
            );
            base_lin = max(oklab_to_linear_srgb(lab), vec3<f32>(0.0));
        }
        let is_comp = (panel.flags & 128u) != 0u;
        let dg = select(vec2<f32>(0.0), sample_density_grad(uv), is_comp);
        let th = sample_cell_thermal(uv);
        let rho_w = smoothstep(0.24, 0.95, max(1.0 + th.y, 0.03));
        let fuel_vis = select(th.y, max(-th.w, 0.0), is_comp);
        let burn_vis = select(th.z, (max(th.w, 0.0) + smoothstep(1.35, 4.8, th.x) * 1.4) * rho_w, is_comp);
        let bg_srgb = eval_chamber_bg_paper_srgb(rf.bg_uv);
        var col = eval_tracer_paper_srgb(
            bg_srgb, base_lin, smoke, rf.normal, refract_amt, is_comp, dg.x, dg.y, fuel_vis, burn_vis,
        );
        if gi_cfg.enabled > 0.5 {
            let gi = textureSampleLevel(gi_tex, gi_sampler, uv, 0.0);
            let paper_shadow = mix(1.0, mix(0.84, 1.0, gi.a), gi_cfg.shadow_depth);
            col *= vec3<f32>(paper_shadow * 0.99 + 0.01, paper_shadow * 0.995 + 0.005, paper_shadow);
            let warm_glow = clamp(gi.rgb * (0.22 * gi_cfg.fire_gi), vec3<f32>(0.0), vec3<f32>(0.55));
            col = clamp(col + warm_glow * vec3<f32>(0.38, 0.24, 0.08), vec3<f32>(0.0), vec3<f32>(1.0));
        }
        return col;
    }

    var hdr = eval_tracer_hdr(uv, is_main);
    if is_main && panel.bloom > 0.001 {
        let bloom_rgb = textureSampleLevel(bloom_tex, bloom_sampler, uv, 0.0).rgb;
        let bloom_scale = select(0.85, 0.48, style_id == 2u);
        hdr += bloom_rgb * (panel.bloom * bloom_scale);
    }
    return apply_tonemap_to_srgb(hdr, tone_mode);
}

@fragment
fn fs_tracer_hdr(in: VsOut) -> @location(0) vec4<f32> {
    let uv = clamp(in.full_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    return vec4<f32>(eval_tracer_hdr(uv, true), 1.0);
}

fn finish_panel(base_color: vec3<f32>, uv: vec2<f32>, is_main: bool, style_id: u32) -> vec3<f32> {
    let is_light = style_id == 1u;
    var color = base_color;
    let px_uv = 1.25 / max(panel.rect_px.z, 1.0);
    let clean_view = (panel.flags & 2048u) != 0u;
    color = overlay_solids(color, uv, px_uv, is_main, style_id, clean_view);

    let bc_tool = (panel.flags & 32u) != 0u;
    let hide_brush = bc_tool || (panel.flags & 64u) != 0u;
    if is_main && !clean_view && !hide_brush && solid_cfg.preview.kind_flags.x == 0u && panel.pointer_uv.x >= 0.0 && panel.pointer_uv.y >= 0.0 {
        let dist = length(uv - panel.pointer_uv);
        let r = max(panel.brush_radius_uv, 0.012);
        let ring = 1.0 - smoothstep(px_uv * 0.8, px_uv * 2.2, abs(dist - r));
        let pressed = (panel.flags & 3u) != 0u;
        if is_light {
            let rc = select(vec3<f32>(0.06, 0.46, 0.43), vec3<f32>(0.08, 0.10, 0.14), pressed);
            color = mix(color, rc, ring * select(0.75, 0.92, pressed));
        } else {
            let rc = select(panel.accent_rgb, vec3<f32>(0.95, 0.98, 1.0), pressed);
            color += rc * ring * select(0.55, 0.85, pressed);
        }
    }

    if is_main {
        if !is_light {
            let v_dist = length((uv - vec2<f32>(0.5)) * vec2<f32>(1.2, 1.2));
            color *= 1.0 - smoothstep(0.52, 1.08, v_dist) * 0.22;
        }
        if !clean_view {
            color = overlay_boundary_edges(color, uv, bc_tool, is_light);
        }
    }
    return color;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let local_px = in.pos.xy - panel.rect_px.xy;
    let size_px = max(panel.rect_px.zw, vec2<f32>(1.0));
    let half_size = size_px * 0.5;
    let sdf = rounded_box_sdf(local_px - half_size, half_size, panel.corner_radius_px);
    let alpha = 1.0 - smoothstep(-0.75, 0.75, sdf);
    if alpha <= 0.001 {
        discard;
    }

    let is_main = (panel.flags & 4u) != 0u;
    let tone_mode = (panel.flags >> 3u) & 3u;
    let is_comp = (panel.flags & 128u) != 0u;
    let style_id = panel.optics_mode & 7u;
    let is_light = style_id == 1u;
    let lic_all = (panel.optics_mode & 256u) != 0u;

    let uv = clamp(local_px / size_px, vec2<f32>(0.0), vec2<f32>(1.0));
    var color: vec3<f32>;
    switch panel.view_mode {
        case 0u: { color = eval_tracer(uv, is_main, tone_mode, style_id); }
        case 1u: {
            if is_comp {
                color = eval_mach_style(sample_cell_thermal(uv).z, style_id);
            } else {
                let spd = clamp(length(sample_vel(uv)) / max(stats.max_speed, NORM_LOW_SPEED_MIN), 0.0, 1.0);
                color = eval_velocity_style(spd, style_id);
            }
        }
        case 2u: {
            color = eval_diverging_style(sample_cell_p(uv), max(stats.max_pressure, NORM_PRESSURE_MIN), 0u, style_id);
        }
        case 3u: {
            if is_comp {
                color = eval_schlieren_classic(sample_density_grad(uv), 0.09, is_light);
            } else {
                color = eval_diverging_style(sample_cell_omega(uv), max(stats.max_vort, NORM_LOW_VORT_MIN), 1u, style_id);
            }
        }
        default: {
            let t_val = sample_cell_thermal(uv).x;
            if is_comp {
                let t_norm = max(max(abs(stats.min_temp), abs(stats.max_temp)), NORM_COMP_TEMP_MIN);
                color = eval_diverging_style(t_val, t_norm, 2u, style_id);
            } else {
                // Asymmetric asinh compression: linear for gentle 20..80 °C plumes, logarithmic up to 1420 °C flames.
                let k = 12.0;
                let t_cold = max(-stats.min_temp, NORM_LOW_TEMP_MIN);
                let t_hot = max(stats.max_temp, NORM_LOW_TEMP_MIN);
                let norm_v = select(
                    asinh(t_val / k) / max(asinh(t_hot / k), 1e-4),
                    asinh(t_val / k) / max(asinh(t_cold / k), 1e-4),
                    t_val < 0.0,
                );
                color = eval_diverging_style(norm_v, 1.0, 2u, style_id);
            }
        }
    }
    if panel.lic_strength > 0.005 && (panel.view_mode == 1u || (lic_all && panel.view_mode != 0u)) {
        let lic = eval_animated_lic(uv);
        color = blend_lic_oil_flow(color, lic.x, lic.y, panel.lic_strength, is_light);
    }
    color = finish_panel(color, uv, is_main, style_id);
    return vec4<f32>(color, alpha);
}

@fragment
fn fs_tracer_composite(in: VsOut) -> @location(0) vec4<f32> {
    let local_px = in.pos.xy - panel.rect_px.xy;
    let size_px = max(panel.rect_px.zw, vec2<f32>(1.0));
    let half_size = size_px * 0.5;
    let sdf = rounded_box_sdf(local_px - half_size, half_size, panel.corner_radius_px);
    let alpha = 1.0 - smoothstep(-0.75, 0.75, sdf);
    if alpha <= 0.001 {
        discard;
    }
    let uv = clamp(local_px / size_px, vec2<f32>(0.0), vec2<f32>(1.0));
    let style_id = panel.optics_mode & 7u;
    let hdr_base = textureSampleLevel(hdr_tex, bloom_sampler, uv, 0.0).rgb;
    let bloom_rgb = textureSampleLevel(bloom_tex, bloom_sampler, uv, 0.0).rgb;
    let bloom_scale = select(0.85, 0.48, style_id == 2u);
    let hdr = hdr_base + bloom_rgb * (panel.bloom * bloom_scale);
    let tone_mode = (panel.flags >> 3u) & 3u;
    let color = apply_tonemap_to_srgb(hdr, tone_mode);
    let is_main = (panel.flags & 4u) != 0u;
    return vec4<f32>(finish_panel(color, uv, is_main, style_id), alpha);
}

fn edge_strip_col(col: vec3<f32>, edge: u32, dist: f32, t: f32, strip: f32, bc_tool: bool, is_light: bool) -> vec3<f32> {
    var out = col;
    let k = min(u32(floor(clamp(t, 0.0, 0.999999) * 64.0)), 63u);
    let val = bc.bins[k][edge];
    let in_col = select(vec3<f32>(0.384, 0.918, 0.827), vec3<f32>(0.06, 0.50, 0.46), is_light);
    let out_col = select(vec3<f32>(0.965, 0.741, 0.310), vec3<f32>(0.76, 0.38, 0.05), is_light);
    if val != 0.0 {
        let is_in = val > 0.0;
        let dash = select(step(0.42, fract(t * 22.0)), 1.0, is_in);
        let m = (1.0 - smoothstep(0.0, strip, dist)) * dash;
        let dim = select(1.0, select(0.45, 1.0, (bc.flags & 1u) != 0u), is_in);
        out = mix(out, select(out_col, in_col, is_in), m * dim * select(0.58, 0.90, bc_tool));
    }
    if bc_tool {
        if (bc.selected_meta & 15u) == edge && t >= bc.overlay_ranges.z && t <= bc.overlay_ranges.w {
            let sel_m = 1.0 - smoothstep(strip * 0.85, strip * 1.35, dist);
            out = mix(out, select(vec3<f32>(0.96, 0.98, 1.0), vec3<f32>(0.08, 0.10, 0.14), is_light), sel_m * 0.48);
        }
        if (bc.hover_meta & 15u) == edge && t >= bc.overlay_ranges.x && t <= bc.overlay_ranges.y {
            let hk = (bc.hover_meta >> 4u) & 3u;
            let wc = select(vec3<f32>(0.85, 0.90, 0.95), vec3<f32>(0.25, 0.28, 0.34), is_light);
            let hc = select(wc, select(out_col, in_col, hk == 1u), hk != 0u);
            out = mix(out, hc, (1.0 - smoothstep(0.0, strip * 1.45, dist)) * 0.55);
        }
    }
    return out;
}

fn overlay_boundary_edges(base: vec3<f32>, uv: vec2<f32>, bc_tool: bool, is_light: bool) -> vec3<f32> {
    let s = select(0.0075, 0.016, bc_tool);
    var c = edge_strip_col(base, 0u, uv.x, uv.y, s, bc_tool, is_light);
    c = edge_strip_col(c, 1u, 1.0 - uv.x, uv.y, s, bc_tool, is_light);
    c = edge_strip_col(c, 2u, uv.y, uv.x, s, bc_tool, is_light);
    return edge_strip_col(c, 3u, 1.0 - uv.y, uv.x, s, bc_tool, is_light);
}
