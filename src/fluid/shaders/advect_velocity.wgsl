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
@group(0) @binding(1) var<storage, read> u_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> u_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_out: array<f32>;
@group(0) @binding(5) var<storage, read> solid_fraction: array<f32>;
@group(0) @binding(6) var<uniform> bc: BoundaryUniform;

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

fn edge_bin_rel(edge: u32, rel_t: f32) -> f32 {
    let a = min(u32(floor(abs(rel_t) * 64.0)), 31u);
    let k = select(31u - a, 32u + a, rel_t >= 0.0);
    let raw = bc.bins[k][edge];
    if raw > 0.0 && (bc.flags & 1u) == 0u {
        return 0.0;
    }
    return raw;
}

fn is_solid_cell(i: u32, j: u32) -> bool {
    return solid_fraction[j * params.vel_n + i] >= params.full_solid;
}

fn is_solid_rel(rel: vec2<f32>) -> bool {
    let n = params.vel_n;
    return is_solid_cell(sym_cell_idx(rel.x, n), sym_cell_idx(rel.y, n));
}

fn sample_u_rel(rel: vec2<f32>) -> f32 {
    let n = params.vel_n;
    let sx = sym_face_span(rel.x * f32(n), n);
    let sy = sym_cell_span(rel.y * f32(n), n);
    let stride = n + 1u;
    let r0 = u_in[sy.i0 * stride + sx.i0] * sx.w0 + u_in[sy.i0 * stride + sx.i1] * sx.w1;
    let r1 = u_in[sy.i1 * stride + sx.i0] * sx.w0 + u_in[sy.i1 * stride + sx.i1] * sx.w1;
    return r0 * sy.w0 + r1 * sy.w1;
}

fn sample_v_rel(rel: vec2<f32>) -> f32 {
    let n = params.vel_n;
    let sx = sym_cell_span(rel.x * f32(n), n);
    let sy = sym_face_span(rel.y * f32(n), n);
    let r0 = v_in[sy.i0 * n + sx.i0] * sx.w0 + v_in[sy.i0 * n + sx.i1] * sx.w1;
    let r1 = v_in[sy.i1 * n + sx.i0] * sx.w0 + v_in[sy.i1 * n + sx.i1] * sx.w1;
    return r0 * sy.w0 + r1 * sy.w1;
}

fn sample_vel_rel(rel: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(sample_u_rel(rel), sample_v_rel(rel));
}

fn trace_fluid_rel(rel: vec2<f32>) -> vec2<f32> {
    let v0 = sample_vel_rel(rel);
    let mid_raw = rel - 0.5 * params.dt * v0;
    let mid = clamp(mid_raw, vec2<f32>(-0.5), vec2<f32>(0.5));
    if is_solid_rel(mid) {
        return rel;
    }
    let vm = sample_vel_rel(mid);
    let back_raw = rel - params.dt * vm;
    let back = clamp(back_raw, vec2<f32>(-0.5), vec2<f32>(0.5));
    if is_solid_rel(back) {
        return mid;
    }
    return back_raw;
}

@compute @workgroup_size(16, 16)
fn advect_u(@builtin(global_invocation_id) gid: vec3<u32>) {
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
    let raw = trace_fluid_rel(rel);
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
fn advect_v(@builtin(global_invocation_id) gid: vec3<u32>) {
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
    let raw = trace_fluid_rel(rel);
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
