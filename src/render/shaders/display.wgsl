// Prepended at runtime with SOLID_SDF_WGSL (ShapeGpu, SolidUniform, shape_sdf).
struct PanelUniform {
    rect_px: vec4<f32>,      // x, y, w, h in physical pixels
    grid_dims: vec2<u32>,    // vel_n, tracer_n
    corner_radius_px: f32,
    view_mode: u32,          // 0=Tracer, 1=Velocity, 2=Pressure, 3=Vorticity, 4=Temperature
    pointer_uv: vec2<f32>,   // [0,1]^2 in sim domain, negative when outside
    brush_radius_uv: f32,
    refraction: f32,         // 0..1 2.5D pseudo-refraction strength
    accent_rgb: vec3<f32>,
    flags: u32,              // bit0=LMB, bit1=RMB, bit2=is_main, bits3..4=tone_map, bit5=boundary_tool
    bloom: f32,              // 0..1 HDR bloom intensity
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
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
    _pad: f32,
};

@group(0) @binding(0) var<uniform> panel: PanelUniform;

@group(1) @binding(0) var<storage, read> u_field: array<f32>;
@group(1) @binding(1) var<storage, read> v_field: array<f32>;
@group(1) @binding(2) var<storage, read> p_field: array<f32>;
@group(1) @binding(3) var<storage, read> omega_field: array<f32>;
@group(1) @binding(4) var<storage, read> temp_field: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read> tracer_field: array<vec4<f32>>;
@group(1) @binding(6) var<storage, read> stats: SimStats;
@group(1) @binding(7) var<storage, read> solid_fraction: array<f32>;
@group(1) @binding(8) var<uniform> solid_cfg: SolidUniform;
@group(1) @binding(9) var<uniform> bc: BoundaryUniform;

@group(2) @binding(0) var bloom_tex: texture_2d<f32>;
@group(2) @binding(1) var bloom_sampler: sampler;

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
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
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

fn eval_fire_hdr(burn: f32) -> vec3<f32> {
    let f = clamp(burn * 0.50, 0.0, 1.5);
    let low = mix(vec3<f32>(0.90, 0.14, 0.01), vec3<f32>(2.10, 0.78, 0.06), clamp(f * 2.4, 0.0, 1.0));
    let mid = mix(low, vec3<f32>(3.00, 2.05, 0.42), smoothstep(0.32, 0.85, f));
    let hot = mix(mid, vec3<f32>(3.70, 3.55, 4.10), smoothstep(0.82, 1.45, f));
    return hot * smoothstep(0.02, 0.22, f);
}

fn sample_tracer(uv: vec2<f32>) -> vec4<f32> {
    let b = bilinear_cell(uv, panel.grid_dims.y);
    return mix(mix(tracer_field[b.idx00], tracer_field[b.idx10], b.tx), mix(tracer_field[b.idx01], tracer_field[b.idx11], b.tx), b.ty);
}

fn sample_solid(uv: vec2<f32>) -> f32 {
    let b = bilinear_cell(uv, panel.grid_dims.x);
    return mix(mix(solid_fraction[b.idx00], solid_fraction[b.idx10], b.tx), mix(solid_fraction[b.idx01], solid_fraction[b.idx11], b.tx), b.ty);
}

fn overlay_solids(base_col: vec3<f32>, uv: vec2<f32>, px_uv: f32, is_main: bool) -> vec3<f32> {
    var col = base_col;
    let s_val = clamp(sample_solid(uv), 0.0, 1.0);
    if s_val > 0.01 {
        var min_d = 1e6;
        var sel_d = 1e6;
        let count = min(solid_cfg.shape_count, 64u);
        for (var k = 0u; k < count; k += 1u) {
            let s = solid_cfg.shapes[k];
            let d = shape_sdf(uv, s);
            min_d = min(min_d, d);
            if (s.kind_flags.y & 1u) != 0u {
                sel_d = min(sel_d, d);
            }
        }
        let bevel = clamp(0.5 + (-uv.x - uv.y + 1.0) * 0.25, 0.35, 0.85);
        let fill = vec3<f32>(0.10, 0.135, 0.185) * (0.85 + 0.35 * bevel);
        let fill_alpha = smoothstep(0.02, 0.92, s_val) * 0.92;
        col = mix(col, fill, fill_alpha);

        // Crisp anti-aliased SDF edge highlight on active obstacles
        if count > 0u {
            let rim = 1.0 - smoothstep(px_uv * 0.7, px_uv * 2.0, abs(min_d));
            let rim_vis = smoothstep(0.05, 0.65, s_val);
            col = mix(col, vec3<f32>(0.48, 0.62, 0.74), rim * rim_vis * 0.75);
        }
        if is_main && sel_d < 1e5 {
            let sel_rim = 1.0 - smoothstep(px_uv * 0.9, px_uv * 2.6, abs(sel_d));
            col = mix(col, vec3<f32>(0.97, 0.98, 1.0), sel_rim * 0.92);
        }
    }

    // Live drag preview shape on main view
    if is_main && solid_cfg.preview.kind_flags.x != 0u {
        let d = shape_sdf(uv, solid_cfg.preview);
        let inside = 1.0 - smoothstep(-px_uv, px_uv, d);
        let outline = 1.0 - smoothstep(px_uv * 0.7, px_uv * 2.1, abs(d));
        let preview_col = vec3<f32>(0.965, 0.741, 0.310);
        col = mix(col, preview_col, inside * 0.16);
        col = mix(col, preview_col, outline * 0.90);
    }
    return col;
}

fn eval_chamber_bg_linear(uv: vec2<f32>) -> vec3<f32> {
    var bg = mix(vec3<f32>(0.0028, 0.0052, 0.0095), vec3<f32>(0.0011, 0.0020, 0.0038), uv.y);
    // Soft chamber ceiling beam for depth
    let beam = exp(-dot(uv - vec2<f32>(0.32, 0.14), uv - vec2<f32>(0.32, 0.14)) * 3.2);
    bg += vec3<f32>(0.004, 0.010, 0.013) * beam;

    let grid = abs(fract(uv * 16.0 - 0.5) - 0.5) / 0.5;
    let line = 1.0 - smoothstep(0.0, 0.045, min(grid.x, grid.y));
    bg += vec3<f32>(0.022, 0.036, 0.050) * line;
    return bg;
}

fn eval_tracer_hdr(uv: vec2<f32>, is_main: bool) -> vec3<f32> {
    let refract_amt = select(0.0, clamp(panel.refraction, 0.0, 1.0), is_main);

    // Construct 2.5D pseudo-normal from smoke optical thickness + thermal heat-wave gradients.
    var normal = vec3<f32>(0.0, 0.0, 1.0);
    var bg_uv = uv;
    var smoke_uv = uv;
    if refract_amt > 0.001 {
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
        let grad_t = vec2<f32>((th_r.x - th_l.x) + (th_r.y - th_l.y) * 0.35, (th_d.x - th_u.x) + (th_d.y - th_u.y) * 0.35) * 0.95;

        let grad = (grad_s + grad_t) * (1.25 * refract_amt);
        normal = normalize(vec3<f32>(-grad.x, -grad.y, 1.0));
        bg_uv = clamp(uv + normal.xy * (0.038 * refract_amt), vec2<f32>(0.0), vec2<f32>(1.0));

        // Thermal shimmer also gently refracts existing smoke behind hot/cold plumes.
        let heat_shift = clamp(-grad_t * (0.014 * refract_amt), vec2<f32>(-0.022), vec2<f32>(0.022));
        smoke_uv = clamp(uv + heat_shift, vec2<f32>(0.0), vec2<f32>(1.0));
    }

    let tr = sample_tracer(smoke_uv);
    let smoke = max(tr.w, 0.0);
    let bg_lin = eval_chamber_bg_linear(bg_uv);
    var hdr = bg_lin;

    if smoke > 1e-4 {
        let inv_s = 1.0 / max(smoke, 1e-4);
        let lab = vec3<f32>(
            clamp(tr.x * inv_s, 0.0, 1.0),
            clamp(tr.y * inv_s, -0.40, 0.40),
            clamp(tr.z * inv_s, -0.40, 0.40),
        );
        let base_lin = max(oklab_to_linear_srgb(lab), vec3<f32>(0.0));

        // Stylized 2.5D lighting: wrap key light + subtle core depth + Fresnel rim sheen.
        let key_dir = normalize(vec3<f32>(-0.42, -0.62, 0.66));
        let ndl = clamp(dot(normal, key_dir) * 0.5 + 0.5, 0.0, 1.0);
        let wrap_shade = mix(1.0, 0.68 + 0.54 * ndl, refract_amt);
        let core_ao = 1.0 - 0.16 * smoothstep(0.65, 1.5, smoke);

        let fresnel = pow(1.0 - clamp(normal.z, 0.0, 1.0), 2.4) * refract_amt;
        let half_v = normalize(key_dir + vec3<f32>(0.0, 0.0, 1.0));
        let spec = pow(max(dot(normal, half_v), 0.0), 24.0) * 0.22 * refract_amt;

        let smoke_lit = base_lin * (wrap_shade * core_ao * 1.12)
            + (base_lin * 0.5 + vec3<f32>(0.5)) * (fresnel * 0.28 + spec);

        // Beer-Lambert optical opacity
        let opacity = 1.0 - exp(-2.4 * smoke);
        hdr = mix(bg_lin, smoke_lit, opacity);
    }

    // Subtle unburned fuel mist + emissive HDR blackbody flame front (incompressible)
    // OR subtle optical Schlieren density-gradient overlay (compressible supersonic mode).
    let is_comp = (panel.flags & 128u) != 0u;
    if is_comp {
        let sch = eval_schlieren_intensity(uv);
        let sch_lin = vec3<f32>(0.55, 0.72, 0.92) * (sch * 0.42);
        hdr = max(hdr, vec3<f32>(0.015, 0.022, 0.032)) + sch_lin;
    } else {
        let th = sample_cell_thermal(uv);
        if th.y > 0.005 {
            let fuel_alpha = (1.0 - exp(-1.1 * th.y)) * 0.15;
            hdr = mix(hdr, vec3<f32>(0.12, 0.42, 0.72), fuel_alpha);
        }
        if th.z > 0.02 {
            hdr += eval_fire_hdr(th.z) * exp(-0.55 * smoke);
        }
    }
    return hdr;
}

fn eval_tracer(uv: vec2<f32>, is_main: bool, tone_mode: u32) -> vec3<f32> {
    var hdr = eval_tracer_hdr(uv, is_main);
    if is_main && panel.bloom > 0.001 {
        let bloom_rgb = textureSampleLevel(bloom_tex, bloom_sampler, uv, 0.0).rgb;
        hdr += bloom_rgb * (panel.bloom * 0.85);
    }
    return apply_tonemap_to_srgb(hdr, tone_mode);
}

@fragment
fn fs_tracer_hdr(in: VsOut) -> @location(0) vec4<f32> {
    let uv = clamp(in.full_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    return vec4<f32>(eval_tracer_hdr(uv, true), 1.0);
}

fn eval_schlieren_intensity(uv: vec2<f32>) -> f32 {
    let eps = 1.0 / f32(panel.grid_dims.x);
    let rl = sample_cell_thermal(vec2<f32>(max(uv.x - eps, 0.0), uv.y)).y;
    let rr = sample_cell_thermal(vec2<f32>(min(uv.x + eps, 1.0), uv.y)).y;
    let ru = sample_cell_thermal(vec2<f32>(uv.x, max(uv.y - eps, 0.0))).y;
    let rd = sample_cell_thermal(vec2<f32>(uv.x, min(uv.y + eps, 1.0))).y;
    let g = length(vec2<f32>(rr - rl, rd - ru)) / (2.0 * eps);
    return 1.0 - exp(-g * 0.075);
}

fn eval_schlieren_view(uv: vec2<f32>) -> vec3<f32> {
    let eps = 1.0 / f32(panel.grid_dims.x);
    let rl = sample_cell_thermal(vec2<f32>(max(uv.x - eps, 0.0), uv.y)).y;
    let rr = sample_cell_thermal(vec2<f32>(min(uv.x + eps, 1.0), uv.y)).y;
    let ru = sample_cell_thermal(vec2<f32>(uv.x, max(uv.y - eps, 0.0))).y;
    let rd = sample_cell_thermal(vec2<f32>(uv.x, min(uv.y + eps, 1.0))).y;
    let gx = (rr - rl) / (2.0 * eps);
    let gy = (rd - ru) / (2.0 * eps);
    let knife = clamp(0.68 + 0.14 * tanh(gx * 0.09) - 0.58 * (1.0 - exp(-length(vec2<f32>(gx, gy)) * 0.085)), 0.03, 0.96);
    return vec3<f32>(knife * 0.94, knife * 0.97, knife);
}

fn eval_mach(uv: vec2<f32>) -> vec3<f32> {
    let m = sample_cell_thermal(uv).z;
    let c0 = mix(vec3<f32>(0.03, 0.05, 0.11), vec3<f32>(0.10, 0.56, 0.84), clamp(m / 0.85, 0.0, 1.0));
    let c1 = mix(c0, vec3<f32>(0.88, 0.96, 0.98), smoothstep(0.82, 1.02, m));
    let c2 = mix(c1, vec3<f32>(0.97, 0.54, 0.16), smoothstep(1.02, 1.65, m));
    return mix(c2, vec3<f32>(0.99, 0.92, 0.55), smoothstep(1.65, 2.6, m));
}

fn eval_velocity(uv: vec2<f32>) -> vec3<f32> {
    if (panel.flags & 128u) != 0u {
        return eval_mach(uv);
    }
    let v = sample_vel(uv);
    let norm = max(stats.max_speed, 0.25);
    let speed = clamp(length(v) / norm, 0.0, 1.0);
    let low = mix(vec3<f32>(0.03, 0.04, 0.07), vec3<f32>(0.86, 0.17, 0.22), clamp(speed * 1.8, 0.0, 1.0));
    return mix(low, vec3<f32>(0.98, 0.88, 0.30), smoothstep(0.48, 1.0, speed));
}

fn diverging_map(val: f32, norm: f32, mid: vec3<f32>, neg_c: vec3<f32>, pos_c: vec3<f32>) -> vec3<f32> {
    let v = clamp(val / norm, -1.0, 1.0);
    return select(mix(mid, pos_c, v), mix(mid, neg_c, -v), v < 0.0);
}

fn eval_pressure(uv: vec2<f32>) -> vec3<f32> {
    return diverging_map(sample_cell_p(uv), max(stats.max_pressure, 0.05), vec3<f32>(0.04, 0.06, 0.09), vec3<f32>(0.24, 0.64, 0.96), vec3<f32>(0.96, 0.32, 0.42));
}

fn eval_vorticity(uv: vec2<f32>) -> vec3<f32> {
    if (panel.flags & 128u) != 0u {
        return eval_schlieren_view(uv);
    }
    return diverging_map(sample_cell_omega(uv), max(stats.max_vort, 1.0), vec3<f32>(0.04, 0.05, 0.08), vec3<f32>(0.64, 0.36, 0.94), vec3<f32>(0.96, 0.78, 0.28));
}

fn eval_temperature(uv: vec2<f32>) -> vec3<f32> {
    return diverging_map(sample_cell_thermal(uv).x, max(max(abs(stats.min_temp), abs(stats.max_temp)), 0.5), vec3<f32>(0.04, 0.06, 0.09), vec3<f32>(0.34, 0.78, 0.98), vec3<f32>(0.98, 0.42, 0.48));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let local_px = in.pos.xy - panel.rect_px.xy;
    let size_px = max(panel.rect_px.zw, vec2<f32>(1.0));
    let half_size = size_px * 0.5;
    let p_centered = local_px - half_size;
    let sdf = rounded_box_sdf(p_centered, half_size, panel.corner_radius_px);
    let alpha = 1.0 - smoothstep(-0.75, 0.75, sdf);
    if alpha <= 0.001 {
        discard;
    }

    let is_main = (panel.flags & 4u) != 0u;
    let tone_mode = (panel.flags >> 3u) & 3u;

    let uv = clamp(local_px / size_px, vec2<f32>(0.0), vec2<f32>(1.0));
    var color: vec3<f32>;
    switch panel.view_mode {
        case 0u: { color = eval_tracer(uv, is_main, tone_mode); }
        case 1u: { color = eval_velocity(uv); }
        case 2u: { color = eval_pressure(uv); }
        case 3u: { color = eval_vorticity(uv); }
        default: { color = eval_temperature(uv); }
    }

    let px_uv = 1.25 / max(size_px.x, 1.0);
    color = overlay_solids(color, uv, px_uv, is_main);

    let bc_tool = (panel.flags & 32u) != 0u;
    let hide_brush = bc_tool || (panel.flags & 64u) != 0u;
    if is_main && !hide_brush && solid_cfg.preview.kind_flags.x == 0u && panel.pointer_uv.x >= 0.0 && panel.pointer_uv.y >= 0.0 {
        let dist = length(uv - panel.pointer_uv);
        let r = max(panel.brush_radius_uv, 0.012);
        let ring = 1.0 - smoothstep(px_uv * 0.8, px_uv * 2.2, abs(dist - r));
        let pressed = (panel.flags & 3u) != 0u;
        let ring_color = select(panel.accent_rgb, vec3<f32>(0.95, 0.98, 1.0), pressed);
        color += ring_color * ring * select(0.55, 0.85, pressed);
    }

    if is_main {
        let v_dist = length((uv - vec2<f32>(0.5)) * vec2<f32>(1.2, 1.2));
        color *= 1.0 - smoothstep(0.52, 1.08, v_dist) * 0.22;
        color = overlay_boundary_edges(color, uv, bc_tool);
    }

    let border = 1.0 - smoothstep(0.0, 1.25, abs(sdf + 0.75));
    color = mix(color, vec3<f32>(0.24, 0.30, 0.38), border * 0.38);

    return vec4<f32>(color, alpha);
}

fn edge_strip_col(col: vec3<f32>, edge: u32, dist: f32, t: f32, strip: f32, bc_tool: bool) -> vec3<f32> {
    var out = col;
    let k = min(u32(floor(clamp(t, 0.0, 0.999999) * 64.0)), 63u);
    let val = bc.bins[k][edge];
    let in_col = vec3<f32>(0.384, 0.918, 0.827);
    let out_col = vec3<f32>(0.965, 0.741, 0.310);
    if val != 0.0 {
        let is_in = val > 0.0;
        let dash = select(step(0.42, fract(t * 22.0)), 1.0, is_in);
        let m = (1.0 - smoothstep(0.0, strip, dist)) * dash;
        let dim = select(1.0, select(0.45, 1.0, (bc.flags & 1u) != 0u), is_in);
        out = mix(out, select(out_col, in_col, is_in), m * dim * select(0.68, 0.90, bc_tool));
    }
    if bc_tool {
        if (bc.selected_meta & 15u) == edge && t >= bc.overlay_ranges.z && t <= bc.overlay_ranges.w {
            let sel_m = 1.0 - smoothstep(strip * 0.85, strip * 1.35, dist);
            out = mix(out, vec3<f32>(0.96, 0.98, 1.0), sel_m * 0.45);
        }
        if (bc.hover_meta & 15u) == edge && t >= bc.overlay_ranges.x && t <= bc.overlay_ranges.y {
            let h_kind = (bc.hover_meta >> 4u) & 3u;
            let h_col = select(vec3<f32>(0.85, 0.90, 0.95), select(out_col, in_col, h_kind == 1u), h_kind != 0u);
            let h_m = 1.0 - smoothstep(0.0, strip * 1.45, dist);
            out = mix(out, h_col, h_m * 0.55);
        }
    }
    return out;
}

fn overlay_boundary_edges(base: vec3<f32>, uv: vec2<f32>, bc_tool: bool) -> vec3<f32> {
    let s = select(0.012, 0.018, bc_tool);
    var c = edge_strip_col(base, 0u, uv.x, uv.y, s, bc_tool);
    c = edge_strip_col(c, 1u, 1.0 - uv.x, uv.y, s, bc_tool);
    c = edge_strip_col(c, 2u, uv.y, uv.x, s, bc_tool);
    return edge_strip_col(c, 3u, 1.0 - uv.y, uv.x, s, bc_tool);
}
