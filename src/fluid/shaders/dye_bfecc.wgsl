struct SimParams {
    vel_n: u32,
    tracer_n: u32,
    dt: f32,
    dx: f32,
    vorticity_eps: f32,
    buoyancy: f32,
    temp_relax: f32,
    temp_max: f32,
    vel_blocks: u32,
    tracer_blocks: u32,
    viscosity: f32,
    fuel_max: f32,
    burn_expansion: f32,
    full_solid: f32,
    probe_uv: vec2<f32>,
    thermal_diff: f32,
    fuel_diff: f32,
    solver_mode: u32,
    diff_substeps: u32,
};

struct BoundaryUniform {
    flags: u32,
    hover_meta: u32,
    selected_meta: u32,
    _pad: u32,
    overlay_ranges: vec4<f32>,
    bins: array<vec4<f32>, 64>,
};


@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> u_field: array<f32>;
@group(0) @binding(2) var<storage, read> v_field: array<f32>;
@group(0) @binding(3) var<storage, read> tracer_in: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> tracer_hat: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> tracer_back: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> tracer_out: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> solid_fraction: array<f32>;
@group(0) @binding(8) var<uniform> bc: BoundaryUniform;
@group(0) @binding(9) var<storage, read> temp_field: array<vec4<f32>>;

struct SymSpan {
    i0: u32,
    i1: u32,
    w0: f32,
    w1: f32,
};

fn sym_cell_idx(rel: f32, n: u32) -> u32 {
    let h = n >> 1u;
    let a = min(u32(floor(abs(rel) * f32(n))), h - 1u);
    return select((h - 1u) - a, h + a, rel >= 0.0);
}

fn sym_cell_span(off: f32, n: u32) -> SymSpan {
    let h = n >> 1u;
    let abs_off = abs(off);
    if abs_off <= 0.5 {
        return SymSpan(h - 1u, h, 0.5 - off, 0.5 + off);
    }
    let a = clamp(abs_off - 0.5, 0.0, f32(h - 1u));
    let k = min(u32(floor(a)), h - 1u);
    let k1 = min(k + 1u, h - 1u);
    let frac = a - f32(k);
    if off >= 0.0 {
        return SymSpan(h + k, h + k1, 1.0 - frac, frac);
    }
    return SymSpan((h - 1u) - k, (h - 1u) - k1, 1.0 - frac, frac);
}

fn sym_face_span(off: f32, n: u32) -> SymSpan {
    let h = n >> 1u;
    let a = clamp(abs(off), 0.0, f32(h));
    let k = min(u32(floor(a)), h);
    let k1 = min(k + 1u, h);
    let frac = a - f32(k);
    if off >= 0.0 {
        return SymSpan(h + k, h + k1, 1.0 - frac, frac);
    }
    return SymSpan(h - k, h - k1, 1.0 - frac, frac);
}

fn is_open_edge_rel(edge: u32, rel_t: f32) -> bool {
    let a = min(u32(floor(abs(rel_t) * 64.0)), 31u);
    let k = select(31u - a, 32u + a, rel_t >= 0.0);
    let raw = bc.bins[k][edge];
    return raw < 0.0 || (raw > 0.0 && (bc.flags & 1u) != 0u);
}

fn crossed_open_edge_rel(rel: vec2<f32>) -> bool {
    return (rel.x < -0.5 && is_open_edge_rel(0u, rel.y))
        || (rel.x > 0.5 && is_open_edge_rel(1u, rel.y))
        || (rel.y < -0.5 && is_open_edge_rel(2u, rel.x))
        || (rel.y > 0.5 && is_open_edge_rel(3u, rel.x));
}

fn is_solid_rel(rel: vec2<f32>) -> bool {
    let n = params.vel_n;
    return solid_fraction[sym_cell_idx(rel.y, n) * n + sym_cell_idx(rel.x, n)] >= params.full_solid;
}

fn sample_vel_rel(rel: vec2<f32>) -> vec2<f32> {
    let n = params.vel_n;
    let fn_f = f32(n);
    let ux = sym_face_span(rel.x * fn_f, n);
    let uy = sym_cell_span(rel.y * fn_f, n);
    let u_stride = n + 1u;
    let ur0 = u_field[uy.i0 * u_stride + ux.i0] * ux.w0 + u_field[uy.i0 * u_stride + ux.i1] * ux.w1;
    let ur1 = u_field[uy.i1 * u_stride + ux.i0] * ux.w0 + u_field[uy.i1 * u_stride + ux.i1] * ux.w1;
    let u_val = ur0 * uy.w0 + ur1 * uy.w1;

    let vx = sym_cell_span(rel.x * fn_f, n);
    let vy = sym_face_span(rel.y * fn_f, n);
    let vr0 = v_field[vy.i0 * n + vx.i0] * vx.w0 + v_field[vy.i0 * n + vx.i1] * vx.w1;
    let vr1 = v_field[vy.i1 * n + vx.i0] * vx.w0 + v_field[vy.i1 * n + vx.i1] * vx.w1;
    let v_val = vr0 * vy.w0 + vr1 * vy.w1;

    return vec2<f32>(u_val, v_val);
}

fn trace_rk2_rel(rel: vec2<f32>, dt: f32) -> vec2<f32> {
    let v0 = sample_vel_rel(rel);
    let mid_raw = rel - 0.5 * dt * v0;
    let mid = clamp(mid_raw, vec2<f32>(-0.5), vec2<f32>(0.5));
    if is_solid_rel(mid) {
        return rel;
    }
    let vm = sample_vel_rel(mid);
    let back_raw = rel - dt * vm;
    let back = clamp(back_raw, vec2<f32>(-0.5), vec2<f32>(0.5));
    return select(back_raw, mid, is_solid_rel(back));
}

fn sample_tracer_in_rel(rel: vec2<f32>) -> vec4<f32> {
    let tn = params.tracer_n;
    let sx = sym_cell_span(rel.x * f32(tn), tn);
    let sy = sym_cell_span(rel.y * f32(tn), tn);
    let r0 = tracer_in[sy.i0 * tn + sx.i0] * sx.w0 + tracer_in[sy.i0 * tn + sx.i1] * sx.w1;
    let r1 = tracer_in[sy.i1 * tn + sx.i0] * sx.w0 + tracer_in[sy.i1 * tn + sx.i1] * sx.w1;
    return r0 * sy.w0 + r1 * sy.w1;
}

fn sample_tracer_hat_rel(rel: vec2<f32>) -> vec4<f32> {
    let tn = params.tracer_n;
    let sx = sym_cell_span(rel.x * f32(tn), tn);
    let sy = sym_cell_span(rel.y * f32(tn), tn);
    let r0 = tracer_hat[sy.i0 * tn + sx.i0] * sx.w0 + tracer_hat[sy.i0 * tn + sx.i1] * sx.w1;
    let r1 = tracer_hat[sy.i1 * tn + sx.i0] * sx.w0 + tracer_hat[sy.i1 * tn + sx.i1] * sx.w1;
    return r0 * sy.w0 + r1 * sy.w1;
}

@compute @workgroup_size(16, 16)
fn advect_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tn = params.tracer_n;
    if gid.x >= tn || gid.y >= tn {
        return;
    }
    let tdx = 1.0 / f32(tn);
    let half_tn = 0.5 * f32(tn);
    let rel = vec2<f32>((f32(gid.x) - half_tn + 0.5) * tdx, (f32(gid.y) - half_tn + 0.5) * tdx);
    let raw_back = trace_rk2_rel(rel, params.dt);
    if crossed_open_edge_rel(raw_back) {
        tracer_hat[gid.y * tn + gid.x] = vec4<f32>(0.0);
    } else {
        tracer_hat[gid.y * tn + gid.x] = sample_tracer_in_rel(clamp(raw_back, vec2<f32>(-0.5), vec2<f32>(0.5)));
    }
}

@compute @workgroup_size(16, 16)
fn advect_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tn = params.tracer_n;
    if gid.x >= tn || gid.y >= tn {
        return;
    }
    let tdx = 1.0 / f32(tn);
    let half_tn = 0.5 * f32(tn);
    let rel = vec2<f32>((f32(gid.x) - half_tn + 0.5) * tdx, (f32(gid.y) - half_tn + 0.5) * tdx);
    let raw_fwd = trace_rk2_rel(rel, -params.dt);
    if crossed_open_edge_rel(raw_fwd) {
        tracer_back[gid.y * tn + gid.x] = tracer_in[gid.y * tn + gid.x];
    } else {
        tracer_back[gid.y * tn + gid.x] = sample_tracer_hat_rel(clamp(raw_fwd, vec2<f32>(-0.5), vec2<f32>(0.5)));
    }
}

@compute @workgroup_size(16, 16)
fn maccormack_combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tn = params.tracer_n;
    if gid.x >= tn || gid.y >= tn {
        return;
    }
    let idx = gid.y * tn + gid.x;
    let tdx = 1.0 / f32(tn);
    let half_tn = 0.5 * f32(tn);
    let rel = vec2<f32>((f32(gid.x) - half_tn + 0.5) * tdx, (f32(gid.y) - half_tn + 0.5) * tdx);
    if is_solid_rel(rel) {
        tracer_out[idx] = vec4<f32>(0.0);
        return;
    }
    let raw_back = trace_rk2_rel(rel, params.dt);
    if crossed_open_edge_rel(raw_back) {
        tracer_out[idx] = vec4<f32>(0.0);
        return;
    }
    let back = clamp(raw_back, vec2<f32>(-0.5), vec2<f32>(0.5));
    let sx = sym_cell_span(back.x * f32(tn), tn);
    let sy = sym_cell_span(back.y * f32(tn), tn);

    let c00 = tracer_in[sy.i0 * tn + sx.i0];
    let c10 = tracer_in[sy.i0 * tn + sx.i1];
    let c01 = tracer_in[sy.i1 * tn + sx.i0];
    let c11 = tracer_in[sy.i1 * tn + sx.i1];
    let lo = min(min(c00, c10), min(c01, c11));
    let hi = max(max(c00, c10), max(c01, c11));

    let phi_corr = tracer_hat[idx] + 0.5 * (tracer_in[idx] - tracer_back[idx]);
    let clamped = clamp(phi_corr, lo, hi);

    // OKLab-safe bounds: smoke & L are non-negative; signed a, b keep full negative/positive range.
    var smoke = max(0.0, clamped.w);
    var l_pre = clamp(clamped.x, 0.0, smoke);
    let max_ab = 0.45 * smoke;
    var a_pre = clamp(clamped.y, -max_ab, max_ab);
    var b_pre = clamp(clamped.z, -max_ab, max_ab);

    // Subtle charcoal soot from active combustion (kept light so fire stays crisp & colored dye stays clean).
    let vn = params.vel_n;
    let si = sym_cell_idx(rel.x, vn);
    let sj = sym_cell_idx(rel.y, vn);
    let burn_rate = select(max(temp_field[sj * vn + si].z, 0.0), 0.0, params.solver_mode == 1u);
    if burn_rate > 0.02 && smoke < 0.60 {
        let soot_add = min(0.60 - smoke, burn_rate * params.dt * 0.24);
        l_pre += 0.24 * soot_add;
        a_pre += 0.004 * soot_add;
        b_pre += 0.008 * soot_add;
        smoke += soot_add;
    }

    if smoke < 1e-6 {
        tracer_out[idx] = vec4<f32>(0.0);
        return;
    }
    tracer_out[idx] = vec4<f32>(l_pre, a_pre, b_pre, smoke);
}
