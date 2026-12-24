// Cohesive CanvasStyle rendering layers (0=Darkroom, 1=Publication, 2=WindTunnel,
// 3=SoapFilm, 4=Thermal), Scientific Optical Filters, and Fine Animated LIC helpers.
// Prepended before display.wgsl at shader compile time (0 extra storage buffers).

// --- Per-Style Chamber Backdrops (Linear HDR for dark styles; Publication uses paper sRGB) ---

fn eval_style_chamber_bg_linear(uv: vec2<f32>, style_id: u32) -> vec3<f32> {
    let grid = abs(fract(uv * 16.0 - 0.5) - 0.5) / 0.5;
    let line = 1.0 - smoothstep(0.0, 0.045, min(grid.x, grid.y));
    switch style_id {
        case 2u: {
            // Wind Tunnel: cool industrial CFD slate-blue with crisp technical grid
            let bg = mix(vec3<f32>(0.010, 0.015, 0.024), vec3<f32>(0.0055, 0.009, 0.015), uv.y);
            return bg + vec3<f32>(0.028, 0.042, 0.060) * line;
        }
        case 3u: {
            // Soap Film: pure optical darkbox with ultra-faint calibration grid
            let bg = mix(vec3<f32>(0.0014, 0.0017, 0.0025), vec3<f32>(0.0008, 0.0010, 0.0015), uv.y);
            return bg + vec3<f32>(0.005, 0.007, 0.010) * line;
        }
        case 4u: {
            // Thermal Lab: deep obsidian combustion darkroom with subtle warm-plum grid
            let bg = mix(vec3<f32>(0.0032, 0.0014, 0.0044), vec3<f32>(0.0012, 0.0006, 0.0018), uv.y);
            return bg + vec3<f32>(0.020, 0.012, 0.022) * line;
        }
        default: {
            return eval_chamber_bg_dark_linear(uv);
        }
    }
}

// --- Scientific CFD Colormaps (perceptually uniform & engineering standards) ---

fn palette_viridis(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.2777273, 0.0054073, 0.3340998);
    let c1 = vec3<f32>(0.1050930, 1.4046135, 1.3845902);
    let c2 = vec3<f32>(-0.3308618, 0.2148476, 0.0950952);
    let c3 = vec3<f32>(-4.6342305, -5.7991010, -19.332441);
    let c4 = vec3<f32>(6.2282700, 14.179934, 56.690552);
    let c5 = vec3<f32>(4.7763848, -13.745146, -65.353035);
    let c6 = vec3<f32>(-5.4354558, 4.6458526, 26.312435);
    return clamp(c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6))))), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Anton Mikhailov / Google AI Turbo: smooth engineering rainbow replacing legacy Fluent Jet.
fn palette_turbo(t_in: f32) -> vec3<f32> {
    let x = clamp(t_in, 0.0, 1.0);
    let kRed4 = vec4<f32>(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    let kGreen4 = vec4<f32>(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    let kBlue4 = vec4<f32>(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    let kRed2 = vec2<f32>(-152.94239396, 59.28637943);
    let kGreen2 = vec2<f32>(4.27729857, 2.82956604);
    let kBlue2 = vec2<f32>(-89.90310912, 27.34824973);
    let v4 = vec4<f32>(1.0, x, x * x, x * x * x);
    let v2 = v4.zw * v4.z;
    return clamp(
        vec3<f32>(
            dot(v4, kRed4) + dot(v2, kRed2),
            dot(v4, kGreen4) + dot(v2, kGreen2),
            dot(v4, kBlue4) + dot(v2, kBlue2),
        ),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

fn palette_inferno(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.0002189, 0.0016510, -0.0194809);
    let c1 = vec3<f32>(0.1065134, 0.5639564, 3.9327124);
    let c2 = vec3<f32>(11.602493, -3.9728540, -15.942394);
    let c3 = vec3<f32>(-41.703995, 17.436398, 44.354145);
    let c4 = vec3<f32>(77.162933, -33.402359, -81.807312);
    let c5 = vec3<f32>(-71.319427, 32.626064, 73.209518);
    let c6 = vec3<f32>(25.131126, -12.242668, -23.070326);
    return clamp(c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6))))), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn palette_soap_irid(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = mix(vec3<f32>(0.018, 0.022, 0.046), vec3<f32>(0.24, 0.30, 0.78), smoothstep(0.0, 0.28, t));
    let c1 = mix(c0, vec3<f32>(0.14, 0.84, 0.78), smoothstep(0.24, 0.58, t));
    let c2 = mix(c1, vec3<f32>(0.82, 0.36, 0.78), smoothstep(0.56, 0.82, t));
    return mix(c2, vec3<f32>(0.99, 0.90, 0.58), smoothstep(0.78, 1.0, t));
}

fn eval_velocity_style(spd: f32, style_id: u32) -> vec3<f32> {
    switch style_id {
        case 1u: { return palette_viridis(spd); }
        case 2u: { return palette_turbo(spd); }
        case 3u: { return palette_soap_irid(spd); }
        case 4u: { return palette_inferno(spd); }
        default: { return colormap_velocity(spd, false); }
    }
}

fn eval_mach_style(m: f32, style_id: u32) -> vec3<f32> {
    if style_id == 0u {
        return colormap_mach(m, false);
    }
    let t = clamp(m / 2.6, 0.0, 1.0);
    var col = eval_velocity_style(t, style_id);
    // Crisp M = 1.0 sonic contour reference line
    let sonic = 1.0 - smoothstep(0.012, 0.050, abs(m - 1.0));
    let line_col = select(vec3<f32>(0.98, 0.99, 1.0), vec3<f32>(0.08, 0.10, 0.14), style_id == 1u);
    col = mix(col, line_col, sonic * 0.75);
    return col;
}

// field_kind: 0=Pressure, 1=Vorticity, 2=Temperature
fn eval_diverging_style(val: f32, norm: f32, field_kind: u32, style_id: u32) -> vec3<f32> {
    switch style_id {
        case 1u: {
            // Publication: ParaView Kenneth Moreland Cool-to-Warm on bright lab paper
            return diverging_map(
                val,
                norm,
                vec3<f32>(0.938, 0.936, 0.930),
                vec3<f32>(0.230, 0.299, 0.754),
                vec3<f32>(0.706, 0.016, 0.150),
            );
        }
        case 2u: {
            // Wind Tunnel: engineering Fluent Blue <-> Slate Neutral <-> Red
            return diverging_map(
                val,
                norm,
                vec3<f32>(0.085, 0.102, 0.128),
                vec3<f32>(0.10, 0.48, 0.96),
                vec3<f32>(0.96, 0.22, 0.16),
            );
        }
        case 3u: {
            // Soap Film: optical darkbox Cyan-Teal <-> Black <-> Pearlescent Magenta-Amber
            let pos_c = select(vec3<f32>(0.96, 0.64, 0.34), vec3<f32>(0.88, 0.42, 0.84), field_kind == 0u);
            return diverging_map(
                val,
                norm,
                vec3<f32>(0.028, 0.032, 0.046),
                vec3<f32>(0.20, 0.84, 0.90),
                pos_c,
            );
        }
        case 4u: {
            // Thermal Lab: Ice-Blue <-> Obsidian Charcoal <-> Warm Amber-Gold
            return diverging_map(
                val,
                norm,
                vec3<f32>(0.055, 0.045, 0.068),
                vec3<f32>(0.24, 0.62, 0.94),
                vec3<f32>(0.99, 0.72, 0.22),
            );
        }
        default: {
            switch field_kind {
                case 0u: { return colormap_pressure(val, norm, false); }
                case 1u: { return colormap_vorticity(val, norm, false); }
                default: { return colormap_temperature(val, norm, false); }
            }
        }
    }
}

// --- Physical Soap-Film Thin-Film Interference (clean optical black chamber) ---

fn thin_film_reflectance(thickness_nm: f32) -> vec3<f32> {
    let opd = 2.0 * 1.333 * max(thickness_nm, 0.0);
    let lambdas = vec3<f32>(650.0, 510.0, 465.0);
    let phase = (6.2831853 * opd) / lambdas;
    let raw = 0.5 - 0.5 * cos(phase);
    let coh = exp(-0.00042 * max(thickness_nm - 180.0, 0.0));
    return clamp(mix(vec3<f32>(0.42, 0.44, 0.48), raw, coh), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn eval_soap_film_hdr(
    bg_uv: vec2<f32>,
    smoke: f32,
    vort_norm: f32,
    normal: vec3<f32>,
    refract_amt: f32,
    is_comp: bool,
    dg: vec2<f32>,
    fuel: f32,
    burn: f32,
    gi: vec4<f32>,
    gi_on: bool,
    shadow_depth: f32,
    fire_gi: f32,
) -> vec3<f32> {
    // Pure, neutral optical darkroom backdrop (no muddy grey background band)
    var hdr = eval_style_chamber_bg_linear(bg_uv, 3u);
    if gi_on {
        let shadow_mul = mix(1.0, mix(0.32, 1.16, gi.a), shadow_depth * 0.85);
        hdr = hdr * shadow_mul + gi.rgb * (0.12 * fire_gi);
    }

    if smoke > 1e-4 {
        let thickness_nm = 150.0 + smoke * 780.0 + vort_norm * 185.0;
        let irid = thin_film_reflectance(thickness_nm);
        let irid_lin = pow(max(irid, vec3<f32>(0.0)), vec3<f32>(1.65)) * 1.50;

        let key_dir = normalize(vec3<f32>(-0.38, -0.58, 0.72));
        let ndl = clamp(dot(normal, key_dir) * 0.5 + 0.5, 0.0, 1.0);
        let half_v = normalize(key_dir + vec3<f32>(0.0, 0.0, 1.0));
        let spec = pow(max(dot(normal, half_v), 0.0), 42.0) * (0.42 + 0.35 * refract_amt);
        let fresnel = pow(1.0 - clamp(normal.z, 0.0, 1.0), 2.2) * (0.38 + 0.35 * refract_amt);

        var film_lit = irid_lin * mix(0.88, 0.65 + 0.60 * ndl, refract_amt)
            + (irid_lin * 0.45 + vec3<f32>(0.55)) * (spec + fresnel * 0.36);
        if gi_on {
            let direct_mul = mix(1.0, mix(0.28, 1.20, gi.a), shadow_depth);
            film_lit = film_lit * direct_mul + (irid_lin * 0.55 + vec3<f32>(0.35)) * gi.rgb * (0.65 * fire_gi);
        }
        hdr = mix(hdr, film_lit, 1.0 - exp(-2.9 * smoke));
    }

    if is_comp {
        let g = length(dg);
        let shock_irid = pow(thin_film_reflectance(220.0 + min(g * 42.0, 900.0)), vec3<f32>(1.6));
        hdr += shock_irid * ((1.0 - exp(-g * 0.085)) * 0.90);
    } else {
        if fuel > 0.005 {
            hdr = mix(hdr, vec3<f32>(0.08, 0.34, 0.62), (1.0 - exp(-1.1 * fuel)) * 0.14);
        }
        if burn > 0.02 {
            hdr += eval_fire_hdr(burn) * exp(-0.45 * smoke);
        }
    }
    return hdr;
}

// --- Classic Knife-Edge Schlieren Optics (darkroom silver-halide / bright-field lab paper) ---

fn eval_schlieren_classic(grad: vec2<f32>, grad_gain: f32, is_light: bool) -> vec3<f32> {
    let knife_x = grad.x * grad_gain;
    let mag_s = length(grad) * grad_gain;
    if is_light {
        let knife = clamp(0.925 + 0.11 * tanh(knife_x) - 0.82 * (1.0 - exp(-mag_s)), 0.04, 0.99);
        return vec3<f32>(knife, knife * 0.996, knife * 0.986);
    }
    let knife = clamp(0.68 + 0.14 * tanh(knife_x) - 0.58 * (1.0 - exp(-mag_s)), 0.03, 0.96);
    return vec3<f32>(knife * 0.94, knife * 0.97, knife);
}

// --- Fine High-Frequency Procedural Noise for Silky Animated LIC ---

fn lic_hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn lic_fine_noise(uv: vec2<f32>) -> f32 {
    let p1 = uv * 340.0;
    let i1 = floor(p1);
    let f1 = fract(p1);
    let u1 = f1 * f1 * (3.0 - 2.0 * f1);
    let n1 = mix(
        mix(lic_hash21(i1), lic_hash21(i1 + vec2<f32>(1.0, 0.0)), u1.x),
        mix(lic_hash21(i1 + vec2<f32>(0.0, 1.0)), lic_hash21(i1 + vec2<f32>(1.0, 1.0)), u1.x),
        u1.y,
    );
    let p2 = uv * 620.0 + vec2<f32>(17.3, 9.1);
    let n2 = lic_hash21(floor(p2));
    return n1 * 0.68 + n2 * 0.32;
}

fn blend_lic_oil_flow(
    base_col: vec3<f32>,
    lic_val: f32,
    speed_mask: f32,
    strength: f32,
    is_light: bool,
) -> vec3<f32> {
    let k = clamp(strength * speed_mask, 0.0, 1.0);
    if k <= 0.001 {
        return base_col;
    }
    let streak = clamp((lic_val - 0.5) * 2.6, -1.0, 1.0);
    if is_light {
        return clamp(base_col * (1.0 + streak * 0.26 * k), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let mul = 1.0 + streak * 0.32 * k;
    let sheen = max(streak, 0.0) * 0.09 * k;
    return clamp(base_col * mul + vec3<f32>(sheen), vec3<f32>(0.0), vec3<f32>(1.0));
}
