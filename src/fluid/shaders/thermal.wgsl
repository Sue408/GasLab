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

const T_IGNITION: f32 = 0.85;

// Packed thermal/combustion cell: (temperature, fuel, burn_rate, 0.0)
@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> u_field: array<f32>;
@group(0) @binding(2) var<storage, read_write> v_field: array<f32>;
@group(0) @binding(3) var<storage, read> temp_in: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> temp_hat: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> temp_back: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> temp_out: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> solid_fraction: array<f32>;
@group(0) @binding(8) var<uniform> bc: BoundaryUniform;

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

fn is_solid(i: u32, j: u32) -> bool {
    return solid_fraction[j * params.vel_n + i] >= params.full_solid;
}

fn is_solid_rel(rel: vec2<f32>) -> bool {
    let n = params.vel_n;
    return is_solid(sym_cell_idx(rel.x, n), sym_cell_idx(rel.y, n));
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

fn sample_th_in_rel(rel: vec2<f32>) -> vec2<f32> {
    let n = params.vel_n;
    let sx = sym_cell_span(rel.x * f32(n), n);
    let sy = sym_cell_span(rel.y * f32(n), n);
    let top = temp_in[sy.i0 * n + sx.i0].xy * sx.w0 + temp_in[sy.i0 * n + sx.i1].xy * sx.w1;
    let bot = temp_in[sy.i1 * n + sx.i0].xy * sx.w0 + temp_in[sy.i1 * n + sx.i1].xy * sx.w1;
    return top * sy.w0 + bot * sy.w1;
}

fn sample_th_hat_rel(rel: vec2<f32>) -> vec2<f32> {
    let n = params.vel_n;
    let sx = sym_cell_span(rel.x * f32(n), n);
    let sy = sym_cell_span(rel.y * f32(n), n);
    let top = temp_hat[sy.i0 * n + sx.i0].xy * sx.w0 + temp_hat[sy.i0 * n + sx.i1].xy * sx.w1;
    let bot = temp_hat[sy.i1 * n + sx.i0].xy * sx.w0 + temp_hat[sy.i1 * n + sx.i1].xy * sx.w1;
    return top * sy.w0 + bot * sy.w1;
}

// Boussinesq buoyancy: y points down, so hot (T > 0) accelerates upward (-y) and cold sinks (+y).
@compute @workgroup_size(16, 16)
fn apply_buoyancy(@builtin(global_invocation_id) gid: vec3<u32>) {
    if params.buoyancy <= 0.0 {
        return;
    }
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;
    if i >= n || j == 0u || j >= n || is_solid(i, j - 1u) || is_solid(i, j) {
        return;
    }
    let t_face = 0.5 * (temp_in[(j - 1u) * n + i].x + temp_in[j * n + i].x);
    let idx = j * n + i;
    v_field[idx] = clamp(v_field[idx] - params.buoyancy * t_face * params.dt, -12.0, 12.0);
}

@compute @workgroup_size(16, 16)
fn temp_advect_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }
    let half_n = 0.5 * f32(n);
    let rel = vec2<f32>(
        (f32(gid.x) - half_n + 0.5) * params.dx,
        (f32(gid.y) - half_n + 0.5) * params.dx,
    );
    let raw_back = trace_rk2_rel(rel, params.dt);
    let val = select(
        sample_th_in_rel(clamp(raw_back, vec2<f32>(-0.5), vec2<f32>(0.5))),
        vec2<f32>(0.0),
        crossed_open_edge_rel(raw_back),
    );
    temp_hat[gid.y * n + gid.x] = vec4<f32>(val, 0.0, 0.0);
}

@compute @workgroup_size(16, 16)
fn temp_advect_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }
    let half_n = 0.5 * f32(n);
    let rel = vec2<f32>(
        (f32(gid.x) - half_n + 0.5) * params.dx,
        (f32(gid.y) - half_n + 0.5) * params.dx,
    );
    let raw_fwd = trace_rk2_rel(rel, -params.dt);
    let val = select(
        sample_th_hat_rel(clamp(raw_fwd, vec2<f32>(-0.5), vec2<f32>(0.5))),
        temp_in[gid.y * n + gid.x].xy,
        crossed_open_edge_rel(raw_fwd),
    );
    temp_back[gid.y * n + gid.x] = vec4<f32>(val, 0.0, 0.0);
}

@compute @workgroup_size(16, 16)
fn temp_maccormack_combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }
    let idx = gid.y * n + gid.x;
    if is_solid(gid.x, gid.y) {
        temp_out[idx] = vec4<f32>(0.0);
        return;
    }
    let half_n = 0.5 * f32(n);
    let rel = vec2<f32>(
        (f32(gid.x) - half_n + 0.5) * params.dx,
        (f32(gid.y) - half_n + 0.5) * params.dx,
    );
    let raw_back = trace_rk2_rel(rel, params.dt);
    if crossed_open_edge_rel(raw_back) {
        temp_out[idx] = vec4<f32>(0.0);
        return;
    }
    let back = clamp(raw_back, vec2<f32>(-0.5), vec2<f32>(0.5));
    let sx = sym_cell_span(back.x * f32(n), n);
    let sy = sym_cell_span(back.y * f32(n), n);

    let v00 = temp_in[sy.i0 * n + sx.i0].xy;
    let v10 = temp_in[sy.i0 * n + sx.i1].xy;
    let v01 = temp_in[sy.i1 * n + sx.i0].xy;
    let v11 = temp_in[sy.i1 * n + sx.i1].xy;
    let lo = min(min(v00, v10), min(v01, v11));
    let hi = max(max(v00, v10), max(v01, v11));

    let corr = temp_hat[idx].xy + 0.5 * (temp_in[idx].xy - temp_back[idx].xy);
    let advected = clamp(corr, lo, hi);

    var t_val = advected.x;
    // Dilute fuel concentration under Low-Mach thermal expansion (conservation of fuel mass: Df/Dt = -f * div(u)).
    let dil = 1.0 / (1.0 + params.burn_expansion * max(temp_in[idx].z, 0.0) * params.dt);
    var f_val = clamp(advected.y * dil, 0.0, params.fuel_max);

    let decay = exp(-max(params.temp_relax, 0.0) * params.dt);
    t_val = clamp(t_val * decay, -params.temp_max, params.temp_max);

    // Low-Mach combustion: fuel above ignition temperature burns exothermically.
    var burn_rate = 0.0;
    if f_val > 1e-4 && t_val > T_IGNITION {
        let ign = smoothstep(T_IGNITION, T_IGNITION + 0.75, t_val);
        let df = min(f_val, (4.2 * ign * f_val) * params.dt);
        f_val = max(0.0, f_val - df);
        burn_rate = df / max(params.dt, 1e-5);
        t_val = clamp(t_val + df * 4.8, -params.temp_max, params.temp_max);
    }

    t_val = select(0.0, t_val, abs(t_val) > 1e-6);
    f_val = select(0.0, f_val, f_val > 1e-5);
    temp_out[idx] = vec4<f32>(t_val, f_val, burn_rate, 0.0);
}

// Explicit diffusion on the corrected advected field, sub-stepped by solver_params.diff_substeps.
@group(0) @binding(9) var<storage, read> diff_src: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> diff_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn temp_diffuse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }
    let i = gid.x;
    let j = gid.y;
    let idx = j * n + i;
    if solid_fraction[idx] >= params.full_solid {
        diff_dst[idx] = vec4<f32>(0.0);
        return;
    }
    let cur = diff_src[idx];
    let im = select(i, i - 1u, i > 0u);
    let ip = min(i + 1u, n - 1u);
    let jm = select(j, j - 1u, j > 0u);
    let jp = min(j + 1u, n - 1u);
    let cl = select(cur, diff_src[j * n + im], solid_fraction[j * n + im] < params.full_solid);
    let cr = select(cur, diff_src[j * n + ip], solid_fraction[j * n + ip] < params.full_solid);
    let cu = select(cur, diff_src[jm * n + i], solid_fraction[jm * n + i] < params.full_solid);
    let cd = select(cur, diff_src[jp * n + i], solid_fraction[jp * n + i] < params.full_solid);
    let nbs = (cl + cr) + (cu + cd);
    let lap = nbs - 4.0 * cur;
    let sub = f32(max(params.diff_substeps, 1u));
    let inv_dx2 = 1.0 / (params.dx * params.dx * sub);
    let alpha_t = params.thermal_diff * params.dt * inv_dx2;
    let alpha_f = params.fuel_diff * params.dt * inv_dx2;
    let t_new = clamp(cur.x + alpha_t * lap.x, -params.temp_max, params.temp_max);
    let f_new = clamp(cur.y + alpha_f * lap.y, 0.0, params.fuel_max);
    diff_dst[idx] = vec4<f32>(t_new, f_new, cur.z, 0.0);
}

@compute @workgroup_size(16, 16)
fn clear_temp_channel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }
    let idx = gid.y * n + gid.x;
    let cur = temp_out[idx];
    temp_out[idx] = vec4<f32>(0.0, cur.y, 0.0, 0.0);
}

@compute @workgroup_size(16, 16)
fn clear_fuel_channel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }
    let idx = gid.y * n + gid.x;
    let cur = temp_out[idx];
    temp_out[idx] = vec4<f32>(cur.x, 0.0, 0.0, 0.0);
}
