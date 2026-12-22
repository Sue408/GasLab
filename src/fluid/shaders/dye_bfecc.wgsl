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
    _pad0: u32,
    _pad1: u32,
};

struct BoundaryUniform {
    flags: u32,
    hover_meta: u32,
    selected_meta: u32,
    _pad: u32,
    overlay_ranges: vec4<f32>,
    bins: array<vec4<f32>, 64>,
};

const FULL_SOLID: f32 = 0.98;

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

fn is_open_edge(edge: u32, t: f32) -> bool {
    let k = min(u32(floor(clamp(t, 0.0, 0.999999) * 64.0)), 63u);
    let raw = bc.bins[k][edge];
    return raw < 0.0 || (raw > 0.0 && (bc.flags & 1u) != 0u);
}

fn crossed_open_edge(p: vec2<f32>) -> bool {
    return (p.x < 0.0 && is_open_edge(0u, p.y))
        || (p.x > 1.0 && is_open_edge(1u, p.y))
        || (p.y < 0.0 && is_open_edge(2u, p.x))
        || (p.y > 1.0 && is_open_edge(3u, p.x));
}

fn is_solid_pos(pos: vec2<f32>) -> bool {
    let n = params.vel_n;
    let i = min(u32(floor(clamp(pos.x, 0.0, 0.999999) * f32(n))), n - 1u);
    let j = min(u32(floor(clamp(pos.y, 0.0, 0.999999) * f32(n))), n - 1u);
    return solid_fraction[j * n + i] >= FULL_SOLID;
}

fn sample_vel(pos: vec2<f32>) -> vec2<f32> {
    let n = params.vel_n;
    let dx = params.dx;

    let ux = clamp(pos.x / dx, 0.0, f32(n));
    let uy = clamp(pos.y / dx - 0.5, 0.0, f32(n - 1u));
    let ui0 = u32(floor(ux));
    let uj0 = u32(floor(uy));
    let ui1 = min(ui0 + 1u, n);
    let uj1 = min(uj0 + 1u, n - 1u);
    let utx = ux - f32(ui0);
    let uty = uy - f32(uj0);
    let u_stride = n + 1u;
    let u_val = mix(
        mix(u_field[uj0 * u_stride + ui0], u_field[uj0 * u_stride + ui1], utx),
        mix(u_field[uj1 * u_stride + ui0], u_field[uj1 * u_stride + ui1], utx),
        uty,
    );

    let vx = clamp(pos.x / dx - 0.5, 0.0, f32(n - 1u));
    let vy = clamp(pos.y / dx, 0.0, f32(n));
    let vi0 = u32(floor(vx));
    let vj0 = u32(floor(vy));
    let vi1 = min(vi0 + 1u, n - 1u);
    let vj1 = min(vj0 + 1u, n);
    let vtx = vx - f32(vi0);
    let vty = vy - f32(vj0);
    let v_val = mix(
        mix(v_field[vj0 * n + vi0], v_field[vj0 * n + vi1], vtx),
        mix(v_field[vj1 * n + vi0], v_field[vj1 * n + vi1], vtx),
        vty,
    );

    return vec2<f32>(u_val, v_val);
}

fn trace_rk2_raw(pos: vec2<f32>, dt: f32) -> vec2<f32> {
    let v0 = sample_vel(pos);
    let mid_raw = pos - 0.5 * dt * v0;
    let mid = clamp(mid_raw, vec2<f32>(0.0), vec2<f32>(1.0));
    if is_solid_pos(mid) {
        return pos;
    }
    let vm = sample_vel(mid);
    let back_raw = pos - dt * vm;
    let back = clamp(back_raw, vec2<f32>(0.0), vec2<f32>(1.0));
    return select(back_raw, mid, is_solid_pos(back));
}

fn sample_tracer_in(pos: vec2<f32>) -> vec4<f32> {
    let tn = params.tracer_n;
    let tdx = 1.0 / f32(tn);
    let fx = clamp(pos.x / tdx - 0.5, 0.0, f32(tn - 1u));
    let fy = clamp(pos.y / tdx - 0.5, 0.0, f32(tn - 1u));
    let i0 = u32(floor(fx));
    let j0 = u32(floor(fy));
    let i1 = min(i0 + 1u, tn - 1u);
    let j1 = min(j0 + 1u, tn - 1u);
    let tx = fx - f32(i0);
    let ty = fy - f32(j0);
    let c00 = tracer_in[j0 * tn + i0];
    let c10 = tracer_in[j0 * tn + i1];
    let c01 = tracer_in[j1 * tn + i0];
    let c11 = tracer_in[j1 * tn + i1];
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn sample_tracer_hat(pos: vec2<f32>) -> vec4<f32> {
    let tn = params.tracer_n;
    let tdx = 1.0 / f32(tn);
    let fx = clamp(pos.x / tdx - 0.5, 0.0, f32(tn - 1u));
    let fy = clamp(pos.y / tdx - 0.5, 0.0, f32(tn - 1u));
    let i0 = u32(floor(fx));
    let j0 = u32(floor(fy));
    let i1 = min(i0 + 1u, tn - 1u);
    let j1 = min(j0 + 1u, tn - 1u);
    let tx = fx - f32(i0);
    let ty = fy - f32(j0);
    let c00 = tracer_hat[j0 * tn + i0];
    let c10 = tracer_hat[j0 * tn + i1];
    let c01 = tracer_hat[j1 * tn + i0];
    let c11 = tracer_hat[j1 * tn + i1];
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

@compute @workgroup_size(16, 16)
fn advect_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tn = params.tracer_n;
    if gid.x >= tn || gid.y >= tn {
        return;
    }
    let tdx = 1.0 / f32(tn);
    let pos = vec2<f32>((f32(gid.x) + 0.5) * tdx, (f32(gid.y) + 0.5) * tdx);
    let raw_back = trace_rk2_raw(pos, params.dt);
    if crossed_open_edge(raw_back) {
        tracer_hat[gid.y * tn + gid.x] = vec4<f32>(0.0);
    } else {
        tracer_hat[gid.y * tn + gid.x] = sample_tracer_in(clamp(raw_back, vec2<f32>(0.0), vec2<f32>(1.0)));
    }
}

@compute @workgroup_size(16, 16)
fn advect_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tn = params.tracer_n;
    if gid.x >= tn || gid.y >= tn {
        return;
    }
    let tdx = 1.0 / f32(tn);
    let pos = vec2<f32>((f32(gid.x) + 0.5) * tdx, (f32(gid.y) + 0.5) * tdx);
    let raw_fwd = trace_rk2_raw(pos, -params.dt);
    if crossed_open_edge(raw_fwd) {
        tracer_back[gid.y * tn + gid.x] = tracer_in[gid.y * tn + gid.x];
    } else {
        tracer_back[gid.y * tn + gid.x] = sample_tracer_hat(clamp(raw_fwd, vec2<f32>(0.0), vec2<f32>(1.0)));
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
    let pos = vec2<f32>((f32(gid.x) + 0.5) * tdx, (f32(gid.y) + 0.5) * tdx);
    if is_solid_pos(pos) {
        tracer_out[idx] = vec4<f32>(0.0);
        return;
    }
    let raw_back = trace_rk2_raw(pos, params.dt);
    if crossed_open_edge(raw_back) {
        tracer_out[idx] = vec4<f32>(0.0);
        return;
    }
    let back = clamp(raw_back, vec2<f32>(0.0), vec2<f32>(1.0));

    let fx = clamp(back.x / tdx - 0.5, 0.0, f32(tn - 1u));
    let fy = clamp(back.y / tdx - 0.5, 0.0, f32(tn - 1u));
    let i0 = u32(floor(fx));
    let j0 = u32(floor(fy));
    let i1 = min(i0 + 1u, tn - 1u);
    let j1 = min(j0 + 1u, tn - 1u);

    let c00 = tracer_in[j0 * tn + i0];
    let c10 = tracer_in[j0 * tn + i1];
    let c01 = tracer_in[j1 * tn + i0];
    let c11 = tracer_in[j1 * tn + i1];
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
    let si = min(u32(floor(clamp(pos.x, 0.0, 0.999999) * f32(vn))), vn - 1u);
    let sj = min(u32(floor(clamp(pos.y, 0.0, 0.999999) * f32(vn))), vn - 1u);
    let burn_rate = max(temp_field[sj * vn + si].z, 0.0);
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
