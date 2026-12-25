// Color-space, tone-mapping, and Darkroom / Daylight scientific colormap helpers.
// Prepended before display.wgsl at shader compile time (zero runtime cost).
// __DISPLAY_NORMS__

fn rounded_box_sdf(p: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let q = abs(p) - (half_size - vec2<f32>(radius));
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

fn agx_default_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4
        - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

// Returns sRGB-encoded AgX display color directly (no extra gamma pass).
fn tonemap_agx_srgb(col: vec3<f32>) -> vec3<f32> {
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    var v = agx_mat * max(col, vec3<f32>(1e-6));
    v = (clamp(log2(v), vec3<f32>(-12.47393), vec3<f32>(4.026069)) + 12.47393) / 16.5;
    return clamp(agx_mat_inv * agx_default_contrast_approx(v), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_filmic_linear(x: vec3<f32>) -> vec3<f32> {
    let v = max(x, vec3<f32>(0.0));
    return clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn apply_tonemap_to_srgb(hdr: vec3<f32>, mode: u32) -> vec3<f32> {
    switch mode {
        case 0u: { return tonemap_agx_srgb(hdr); }
        case 1u: { return linear_to_srgb(tonemap_filmic_linear(hdr)); }
        default: { return linear_to_srgb(clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0))); }
    }
}

fn oklab_to_linear_srgb(lab: vec3<f32>) -> vec3<f32> {
    let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    let s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    return vec3<f32>(
         4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    );
}

fn eval_fire_hdr(burn: f32) -> vec3<f32> {
    let f = clamp(burn * 0.50, 0.0, 1.5);
    let low = mix(vec3<f32>(0.90, 0.14, 0.01), vec3<f32>(2.10, 0.78, 0.06), clamp(f * 2.4, 0.0, 1.0));
    let mid = mix(low, vec3<f32>(3.00, 2.05, 0.42), smoothstep(0.32, 0.85, f));
    let hot = mix(mid, vec3<f32>(3.70, 3.55, 4.10), smoothstep(0.82, 1.45, f));
    return hot * smoothstep(0.02, 0.22, f);
}

fn eval_chamber_bg_dark_linear(uv: vec2<f32>) -> vec3<f32> {
    var bg = mix(vec3<f32>(0.0028, 0.0052, 0.0095), vec3<f32>(0.0011, 0.0020, 0.0038), uv.y);
    let beam = exp(-dot(uv - vec2<f32>(0.32, 0.14), uv - vec2<f32>(0.32, 0.14)) * 3.2);
    bg += vec3<f32>(0.004, 0.010, 0.013) * beam;
    let grid = abs(fract(uv * 16.0 - 0.5) - 0.5) / 0.5;
    let line = 1.0 - smoothstep(0.0, 0.045, min(grid.x, grid.y));
    bg += vec3<f32>(0.022, 0.036, 0.050) * line;
    return bg;
}

// Warm lab-paper backdrop (sRGB) with subtle architectural graph lines.
fn eval_chamber_bg_paper_srgb(uv: vec2<f32>) -> vec3<f32> {
    let paper = mix(vec3<f32>(0.980, 0.976, 0.962), vec3<f32>(0.964, 0.958, 0.942), uv.y);
    let grid = abs(fract(uv * 16.0 - 0.5) - 0.5) / 0.5;
    let line = 1.0 - smoothstep(0.0, 0.042, min(grid.x, grid.y));
    return mix(paper, vec3<f32>(0.885, 0.878, 0.858), line * 0.65);
}

// Beer-Lambert ink-in-water shading on warm lab paper.
fn eval_tracer_paper_srgb(
    bg_srgb: vec3<f32>,
    base_lin: vec3<f32>,
    smoke: f32,
    normal: vec3<f32>,
    refract_amt: f32,
    is_comp: bool,
    sch_gx: f32,
    sch_gy: f32,
    fuel: f32,
    burn: f32,
) -> vec3<f32> {
    var col = bg_srgb;

    if smoke > 1e-4 {
        let raw_srgb = clamp(linear_to_srgb(base_lin), vec3<f32>(0.0), vec3<f32>(1.0));
        let luma = dot(raw_srgb, vec3<f32>(0.299, 0.587, 0.114));
        let chroma = max(max(raw_srgb.r, raw_srgb.g), raw_srgb.b) - min(min(raw_srgb.r, raw_srgb.g), raw_srgb.b);
        // Deepen pastel/white smoke into crisp ink pigment so Warm White reads as slate-ink on paper.
        let deep_chroma = clamp((raw_srgb - vec3<f32>(luma)) * 1.45 + vec3<f32>(luma * 0.72), vec3<f32>(0.04), vec3<f32>(0.88));
        let slate_ink = vec3<f32>(0.26, 0.31, 0.38);
        let ink_rgb = mix(slate_ink, deep_chroma, smoothstep(0.08, 0.30, chroma));

        // Beer-Lambert spectral transmittance: denser dye absorbs complementary wavelengths cleanly.
        let absorb = (vec3<f32>(1.0) - ink_rgb) * (1.85 * smoke);
        var transmitted = bg_srgb * exp(-absorb);

        // Gentle 2.5D relief shading without washing out paper contrast
        let key_dir = normalize(vec3<f32>(-0.42, -0.62, 0.66));
        let ndl = clamp(dot(normal, key_dir) * 0.5 + 0.5, 0.0, 1.0);
        let relief = mix(1.0, 0.88 + 0.18 * ndl, refract_amt);
        transmitted = clamp(transmitted * relief, vec3<f32>(0.0), vec3<f32>(1.0));

        let alpha = 1.0 - exp(-2.2 * smoke);
        col = mix(bg_srgb, transmitted, alpha);
    }

    if is_comp {
        // Subtle wind-tunnel knife-edge schlieren lines over paper ink
        let mag = length(vec2<f32>(sch_gx, sch_gy));
        let shock = 1.0 - exp(-mag * 0.085);
        let edge = 0.09 * tanh(sch_gx * 0.09);
        col = clamp(col + vec3<f32>(edge), vec3<f32>(0.0), vec3<f32>(1.0));
        col = mix(col, vec3<f32>(0.09, 0.11, 0.15), shock * 0.68);
    } else {
        if fuel > 0.005 {
            let f_a = (1.0 - exp(-1.15 * fuel)) * 0.24;
            col = mix(col, vec3<f32>(0.10, 0.44, 0.76), f_a);
        }
        if burn > 0.02 {
            // Vivid amber-orange flame with slight warm-soot rim so flames stay legible on paper
            let f = clamp(burn * 0.55, 0.0, 1.3);
            let soot_halo = smoothstep(0.02, 0.22, f) * 0.22;
            col = mix(col, vec3<f32>(0.32, 0.16, 0.10), soot_halo);
            let c0 = mix(vec3<f32>(0.85, 0.20, 0.04), vec3<f32>(0.97, 0.48, 0.07), clamp(f * 1.8, 0.0, 1.0));
            let c1 = mix(c0, vec3<f32>(1.00, 0.84, 0.26), smoothstep(0.35, 0.95, f));
            let flame = mix(c1, vec3<f32>(1.00, 0.98, 0.92), smoothstep(0.95, 1.30, f));
            col = mix(col, flame, smoothstep(0.03, 0.30, f));
        }
    }
    return col;
}

fn diverging_map(val: f32, norm: f32, mid: vec3<f32>, neg_c: vec3<f32>, pos_c: vec3<f32>) -> vec3<f32> {
    let v = clamp(val / norm, -1.0, 1.0);
    return select(mix(mid, pos_c, v), mix(mid, neg_c, -v), v < 0.0);
}

fn colormap_schlieren(gx: f32, gy: f32, grad_gain: f32, is_light: bool) -> vec3<f32> {
    let knife_x = gx * grad_gain;
    let mag_s = length(vec2<f32>(gx, gy)) * grad_gain;
    if is_light {
        // Classic bright NASA wind-tunnel schlieren photograph: silver-paper field + dark crisp shocks
        let knife = clamp(0.925 + 0.11 * tanh(knife_x) - 0.82 * (1.0 - exp(-mag_s)), 0.04, 0.99);
        return vec3<f32>(knife, knife * 0.996, knife * 0.986);
    }
    let knife = clamp(0.68 + 0.14 * tanh(knife_x) - 0.58 * (1.0 - exp(-mag_s)), 0.03, 0.96);
    return vec3<f32>(knife * 0.94, knife * 0.97, knife);
}

fn colormap_mach(m: f32, is_light: bool) -> vec3<f32> {
    if is_light {
        let sub = mix(vec3<f32>(0.955, 0.962, 0.975), vec3<f32>(0.12, 0.52, 0.84), clamp(m / 0.92, 0.0, 1.0));
        let sup0 = mix(vec3<f32>(0.95, 0.56, 0.12), vec3<f32>(0.78, 0.11, 0.16), smoothstep(1.02, 1.85, m));
        let sup = mix(sup0, vec3<f32>(0.42, 0.04, 0.16), smoothstep(1.85, NORM_MACH_MAX, m));
        var col = select(sup, sub, m < 1.0);
        // Crisp dark charcoal M = 1.0 sonic contour line on bright paper
        let sonic = 1.0 - smoothstep(0.012, 0.055, abs(m - 1.0));
        col = mix(col, vec3<f32>(0.08, 0.10, 0.14), sonic * 0.85);
        return col;
    }
    let c0 = mix(vec3<f32>(0.03, 0.05, 0.11), vec3<f32>(0.10, 0.56, 0.84), clamp(m / 0.85, 0.0, 1.0));
    let c1 = mix(c0, vec3<f32>(0.88, 0.96, 0.98), smoothstep(0.82, 1.02, m));
    let c2 = mix(c1, vec3<f32>(0.97, 0.54, 0.16), smoothstep(1.02, 1.65, m));
    return mix(c2, vec3<f32>(0.99, 0.92, 0.55), smoothstep(1.65, NORM_MACH_MAX, m));
}

fn colormap_velocity(speed: f32, is_light: bool) -> vec3<f32> {
    if is_light {
        let c0 = mix(vec3<f32>(0.965, 0.968, 0.960), vec3<f32>(0.14, 0.62, 0.58), clamp(speed * 2.1, 0.0, 1.0));
        let c1 = mix(c0, vec3<f32>(0.14, 0.32, 0.72), smoothstep(0.35, 0.72, speed));
        return mix(c1, vec3<f32>(0.82, 0.22, 0.12), smoothstep(0.68, 1.0, speed));
    }
    let low = mix(vec3<f32>(0.03, 0.04, 0.07), vec3<f32>(0.86, 0.17, 0.22), clamp(speed * 1.8, 0.0, 1.0));
    return mix(low, vec3<f32>(0.98, 0.88, 0.30), smoothstep(0.48, 1.0, speed));
}

fn colormap_pressure(val: f32, norm: f32, is_light: bool) -> vec3<f32> {
    if is_light {
        return diverging_map(val, norm, vec3<f32>(0.978, 0.974, 0.960), vec3<f32>(0.14, 0.42, 0.84), vec3<f32>(0.84, 0.16, 0.26));
    }
    return diverging_map(val, norm, vec3<f32>(0.04, 0.06, 0.09), vec3<f32>(0.24, 0.64, 0.96), vec3<f32>(0.96, 0.32, 0.42));
}

fn colormap_vorticity(val: f32, norm: f32, is_light: bool) -> vec3<f32> {
    if is_light {
        return diverging_map(val, norm, vec3<f32>(0.978, 0.974, 0.960), vec3<f32>(0.42, 0.20, 0.76), vec3<f32>(0.84, 0.46, 0.06));
    }
    return diverging_map(val, norm, vec3<f32>(0.04, 0.05, 0.08), vec3<f32>(0.64, 0.36, 0.94), vec3<f32>(0.96, 0.78, 0.28));
}

fn colormap_temperature(val: f32, norm: f32, is_light: bool) -> vec3<f32> {
    if is_light {
        return diverging_map(val, norm, vec3<f32>(0.978, 0.974, 0.960), vec3<f32>(0.06, 0.50, 0.82), vec3<f32>(0.88, 0.26, 0.08));
    }
    return diverging_map(val, norm, vec3<f32>(0.04, 0.06, 0.09), vec3<f32>(0.34, 0.78, 0.98), vec3<f32>(0.98, 0.42, 0.48));
}
