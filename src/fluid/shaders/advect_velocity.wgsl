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
@group(0) @binding(3) var<storage, read_write> u_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> u_back: array<f32>;
@group(0) @binding(6) var<storage, read_write> v_back: array<f32>;
@group(0) @binding(7) var<storage, read> solid_fraction: array<f32>;
@group(0) @binding(8) var<uniform> bc: BoundaryUniform;

// __SYM_SAMPLE__

fn sample_u_hat_rel(rel: vec2<f32>) -> f32 {
    let n = params.vel_n;
    let sx = sym_face_span(rel.x * f32(n), n);
    let sy = sym_cell_span(rel.y * f32(n), n);
    let stride = n + 1u;
    let r0 = u_out[sy.i0 * stride + sx.i0] * sx.w0 + u_out[sy.i0 * stride + sx.i1] * sx.w1;
    let r1 = u_out[sy.i1 * stride + sx.i0] * sx.w0 + u_out[sy.i1 * stride + sx.i1] * sx.w1;
    return r0 * sy.w0 + r1 * sy.w1;
}

fn sample_v_hat_rel(rel: vec2<f32>) -> f32 {
    let n = params.vel_n;
    let sx = sym_cell_span(rel.x * f32(n), n);
    let sy = sym_face_span(rel.y * f32(n), n);
    let r0 = v_out[sy.i0 * n + sx.i0] * sx.w0 + v_out[sy.i0 * n + sx.i1] * sx.w1;
    let r1 = v_out[sy.i1 * n + sx.i0] * sx.w0 + v_out[sy.i1 * n + sx.i1] * sx.w1;
    return r0 * sy.w0 + r1 * sy.w1;
}

fn u_face_touches_solid(fi: u32, cj: u32, n: u32) -> bool {
    if fi == 0u {
        return is_solid_cell(0u, cj);
    }
    if fi >= n {
        return is_solid_cell(n - 1u, cj);
    }
    return is_solid_cell(fi - 1u, cj) || is_solid_cell(fi, cj);
}

fn v_face_touches_solid(ci: u32, fj: u32, n: u32) -> bool {
    if fj == 0u {
        return is_solid_cell(ci, 0u);
    }
    if fj >= n {
        return is_solid_cell(ci, n - 1u);
    }
    return is_solid_cell(ci, fj - 1u) || is_solid_cell(ci, fj);
}

// Pass 1: 1st-order RK2 semi-Lagrangian predictor -> stored into u_out / v_out as hat fields.
@compute @workgroup_size(16, 16)
fn advect_u_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;
    if i > n || j >= n {
        return;
    }
    let idx = j * (n + 1u) + i;
    let half_n = 0.5 * f32(n);
    let rel_y = (f32(j) - half_n + 0.5) * params.dx;
    if i == 0u {
        let bv = edge_bin_rel(0u, rel_y);
        if is_solid_cell(0u, j) || bv == 0.0 {
            u_out[idx] = 0.0;
            return;
        }
        if bv > 0.0 {
            u_out[idx] = bv;
            return;
        }
    } else if i == n {
        let bv = edge_bin_rel(1u, rel_y);
        if is_solid_cell(n - 1u, j) || bv == 0.0 {
            u_out[idx] = 0.0;
            return;
        }
        if bv > 0.0 {
            u_out[idx] = -bv;
            return;
        }
    } else if is_solid_cell(i - 1u, j) || is_solid_cell(i, j) {
        u_out[idx] = 0.0;
        return;
    }

    let rel = vec2<f32>((f32(i) - half_n) * params.dx, rel_y);
    let raw = trace_rk2_rel(rel, params.dt);
    let clamped = clamp(raw, vec2<f32>(-0.5), vec2<f32>(0.5));
    let bl = edge_bin_rel(0u, raw.y);
    let br = edge_bin_rel(1u, raw.y);
    let bt = edge_bin_rel(2u, raw.x);
    let bb = edge_bin_rel(3u, raw.x);
    if raw.x < -0.5 && bl > 0.0 {
        u_out[idx] = bl;
    } else if raw.x > 0.5 && br > 0.0 {
        u_out[idx] = -br;
    } else if (raw.y < -0.5 && bt > 0.0) || (raw.y > 0.5 && bb > 0.0) {
        u_out[idx] = 0.0;
    } else {
        let sampled = sample_u_rel(clamped);
        let backflow = (raw.x < -0.5 && bl < 0.0)
            || (raw.x > 0.5 && br < 0.0)
            || (raw.y < -0.5 && bt < 0.0)
            || (raw.y > 0.5 && bb < 0.0);
        u_out[idx] = select(sampled, sampled * 0.85, backflow);
    }
}

@compute @workgroup_size(16, 16)
fn advect_v_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;
    if i >= n || j > n {
        return;
    }
    let idx = j * n + i;
    let half_n = 0.5 * f32(n);
    let rel_x = (f32(i) - half_n + 0.5) * params.dx;
    if j == 0u {
        let bv = edge_bin_rel(2u, rel_x);
        if is_solid_cell(i, 0u) || bv == 0.0 {
            v_out[idx] = 0.0;
            return;
        }
        if bv > 0.0 {
            v_out[idx] = bv;
            return;
        }
    } else if j == n {
        let bv = edge_bin_rel(3u, rel_x);
        if is_solid_cell(i, n - 1u) || bv == 0.0 {
            v_out[idx] = 0.0;
            return;
        }
        if bv > 0.0 {
            v_out[idx] = -bv;
            return;
        }
    } else if is_solid_cell(i, j - 1u) || is_solid_cell(i, j) {
        v_out[idx] = 0.0;
        return;
    }

    let rel = vec2<f32>(rel_x, (f32(j) - half_n) * params.dx);
    let raw = trace_rk2_rel(rel, params.dt);
    let clamped = clamp(raw, vec2<f32>(-0.5), vec2<f32>(0.5));
    let bl = edge_bin_rel(0u, raw.y);
    let br = edge_bin_rel(1u, raw.y);
    let bt = edge_bin_rel(2u, raw.x);
    let bb = edge_bin_rel(3u, raw.x);
    if raw.y < -0.5 && bt > 0.0 {
        v_out[idx] = bt;
    } else if raw.y > 0.5 && bb > 0.0 {
        v_out[idx] = -bb;
    } else if (raw.x < -0.5 && bl > 0.0) || (raw.x > 0.5 && br > 0.0) {
        v_out[idx] = 0.0;
    } else {
        let sampled = sample_v_rel(clamped);
        let backflow = (raw.x < -0.5 && bl < 0.0)
            || (raw.x > 0.5 && br < 0.0)
            || (raw.y < -0.5 && bt < 0.0)
            || (raw.y > 0.5 && bb < 0.0);
        v_out[idx] = select(sampled, sampled * 0.85, backflow);
    }
}

// Pass 2: Reverse semi-Lagrangian error estimate -> u_back / v_back.
@compute @workgroup_size(16, 16)
fn advect_u_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;
    if i > n || j >= n {
        return;
    }
    let idx = j * (n + 1u) + i;
    if i == 0u || i == n || is_solid_cell(i - 1u, j) || is_solid_cell(i, j) {
        u_back[idx] = u_field[idx];
        return;
    }
    let half_n = 0.5 * f32(n);
    let rel = vec2<f32>((f32(i) - half_n) * params.dx, (f32(j) - half_n + 0.5) * params.dx);
    let raw_fwd = trace_rk2_rel(rel, -params.dt);
    if abs(raw_fwd.x) > 0.5 || abs(raw_fwd.y) > 0.5 || is_solid_rel(raw_fwd) {
        u_back[idx] = u_field[idx];
    } else {
        u_back[idx] = sample_u_hat_rel(raw_fwd);
    }
}

@compute @workgroup_size(16, 16)
fn advect_v_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;
    if i >= n || j > n {
        return;
    }
    let idx = j * n + i;
    if j == 0u || j == n || is_solid_cell(i, j - 1u) || is_solid_cell(i, j) {
        v_back[idx] = v_field[idx];
        return;
    }
    let half_n = 0.5 * f32(n);
    let rel = vec2<f32>((f32(i) - half_n + 0.5) * params.dx, (f32(j) - half_n) * params.dx);
    let raw_fwd = trace_rk2_rel(rel, -params.dt);
    if abs(raw_fwd.x) > 0.5 || abs(raw_fwd.y) > 0.5 || is_solid_rel(raw_fwd) {
        v_back[idx] = v_field[idx];
    } else {
        v_back[idx] = sample_v_hat_rel(raw_fwd);
    }
}

// Pass 3: Symmetric MacCormack correction clamped strictly to the 2x2 donor face stencil [lo, hi].
@compute @workgroup_size(16, 16)
fn maccormack_combine_u(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;
    if i == 0u || i >= n || j >= n {
        return;
    }
    if is_solid_cell(i - 1u, j) || is_solid_cell(i, j) {
        return;
    }
    let half_n = 0.5 * f32(n);
    let rel = vec2<f32>((f32(i) - half_n) * params.dx, (f32(j) - half_n + 0.5) * params.dx);
    let raw = trace_rk2_rel(rel, params.dt);
    if abs(raw.x) > 0.5 || abs(raw.y) > 0.5 {
        return;
    }
    let sx = sym_face_span(raw.x * f32(n), n);
    let sy = sym_cell_span(raw.y * f32(n), n);
    if u_face_touches_solid(sx.i0, sy.i0, n)
        || u_face_touches_solid(sx.i1, sy.i0, n)
        || u_face_touches_solid(sx.i0, sy.i1, n)
        || u_face_touches_solid(sx.i1, sy.i1, n)
    {
        return;
    }
    let stride = n + 1u;
    let c00 = u_field[sy.i0 * stride + sx.i0];
    let c10 = u_field[sy.i0 * stride + sx.i1];
    let c01 = u_field[sy.i1 * stride + sx.i0];
    let c11 = u_field[sy.i1 * stride + sx.i1];
    let lo = min(min(c00, c10), min(c01, c11));
    let hi = max(max(c00, c10), max(c01, c11));

    let idx = j * stride + i;
    let u_corr = u_out[idx] + 0.5 * (u_field[idx] - u_back[idx]);
    u_out[idx] = clamp(u_corr, lo, hi);
}

@compute @workgroup_size(16, 16)
fn maccormack_combine_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;
    if i >= n || j == 0u || j >= n {
        return;
    }
    if is_solid_cell(i, j - 1u) || is_solid_cell(i, j) {
        return;
    }
    let half_n = 0.5 * f32(n);
    let rel = vec2<f32>((f32(i) - half_n + 0.5) * params.dx, (f32(j) - half_n) * params.dx);
    let raw = trace_rk2_rel(rel, params.dt);
    if abs(raw.x) > 0.5 || abs(raw.y) > 0.5 {
        return;
    }
    let sx = sym_cell_span(raw.x * f32(n), n);
    let sy = sym_face_span(raw.y * f32(n), n);
    if v_face_touches_solid(sx.i0, sy.i0, n)
        || v_face_touches_solid(sx.i1, sy.i0, n)
        || v_face_touches_solid(sx.i0, sy.i1, n)
        || v_face_touches_solid(sx.i1, sy.i1, n)
    {
        return;
    }
    let c00 = v_field[sy.i0 * n + sx.i0];
    let c10 = v_field[sy.i0 * n + sx.i1];
    let c01 = v_field[sy.i1 * n + sx.i0];
    let c11 = v_field[sy.i1 * n + sx.i1];
    let lo = min(min(c00, c10), min(c01, c11));
    let hi = max(max(c00, c10), max(c01, c11));

    let idx = j * n + i;
    let v_corr = v_out[idx] + 0.5 * (v_field[idx] - v_back[idx]);
    v_out[idx] = clamp(v_corr, lo, hi);
}
