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
@group(0) @binding(2) var<storage, read_write> v_field: array<f32>;
@group(0) @binding(3) var<storage, read> temp_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> temp_hat: array<f32>;
@group(0) @binding(5) var<storage, read_write> temp_back: array<f32>;
@group(0) @binding(6) var<storage, read_write> temp_out: array<f32>;
@group(0) @binding(7) var<storage, read> solid_fraction: array<f32>;
@group(0) @binding(8) var<uniform> bc: BoundaryUniform;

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

fn is_solid(i: u32, j: u32) -> bool {
    return solid_fraction[j * params.vel_n + i] >= FULL_SOLID;
}

fn is_solid_pos(pos: vec2<f32>) -> bool {
    let n = params.vel_n;
    let i = min(u32(floor(clamp(pos.x, 0.0, 0.999999) * f32(n))), n - 1u);
    let j = min(u32(floor(clamp(pos.y, 0.0, 0.999999) * f32(n))), n - 1u);
    return is_solid(i, j);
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

fn sample_temp_in(pos: vec2<f32>) -> f32 {
    let n = params.vel_n;
    let fx = clamp(pos.x / params.dx - 0.5, 0.0, f32(n - 1u));
    let fy = clamp(pos.y / params.dx - 0.5, 0.0, f32(n - 1u));
    let i0 = u32(floor(fx));
    let j0 = u32(floor(fy));
    let i1 = min(i0 + 1u, n - 1u);
    let j1 = min(j0 + 1u, n - 1u);
    let tx = fx - f32(i0);
    let ty = fy - f32(j0);
    return mix(
        mix(temp_in[j0 * n + i0], temp_in[j0 * n + i1], tx),
        mix(temp_in[j1 * n + i0], temp_in[j1 * n + i1], tx),
        ty,
    );
}

fn sample_temp_hat(pos: vec2<f32>) -> f32 {
    let n = params.vel_n;
    let fx = clamp(pos.x / params.dx - 0.5, 0.0, f32(n - 1u));
    let fy = clamp(pos.y / params.dx - 0.5, 0.0, f32(n - 1u));
    let i0 = u32(floor(fx));
    let j0 = u32(floor(fy));
    let i1 = min(i0 + 1u, n - 1u);
    let j1 = min(j0 + 1u, n - 1u);
    let tx = fx - f32(i0);
    let ty = fy - f32(j0);
    return mix(
        mix(temp_hat[j0 * n + i0], temp_hat[j0 * n + i1], tx),
        mix(temp_hat[j1 * n + i0], temp_hat[j1 * n + i1], tx),
        ty,
    );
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
    let t_face = 0.5 * (temp_in[(j - 1u) * n + i] + temp_in[j * n + i]);
    let idx = j * n + i;
    v_field[idx] = clamp(v_field[idx] - (2.0 * params.buoyancy) * t_face * params.dt, -12.0, 12.0);
}

@compute @workgroup_size(16, 16)
fn temp_advect_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }
    let pos = vec2<f32>((f32(gid.x) + 0.5) * params.dx, (f32(gid.y) + 0.5) * params.dx);
    let raw_back = trace_rk2_raw(pos, params.dt);
    temp_hat[gid.y * n + gid.x] = select(
        sample_temp_in(clamp(raw_back, vec2<f32>(0.0), vec2<f32>(1.0))),
        0.0,
        crossed_open_edge(raw_back),
    );
}

@compute @workgroup_size(16, 16)
fn temp_advect_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }
    let pos = vec2<f32>((f32(gid.x) + 0.5) * params.dx, (f32(gid.y) + 0.5) * params.dx);
    let raw_fwd = trace_rk2_raw(pos, -params.dt);
    temp_back[gid.y * n + gid.x] = select(
        sample_temp_hat(clamp(raw_fwd, vec2<f32>(0.0), vec2<f32>(1.0))),
        temp_in[gid.y * n + gid.x],
        crossed_open_edge(raw_fwd),
    );
}

@compute @workgroup_size(16, 16)
fn temp_maccormack_combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }
    let idx = gid.y * n + gid.x;
    if is_solid(gid.x, gid.y) {
        temp_out[idx] = 0.0;
        return;
    }
    let pos = vec2<f32>((f32(gid.x) + 0.5) * params.dx, (f32(gid.y) + 0.5) * params.dx);
    let raw_back = trace_rk2_raw(pos, params.dt);
    if crossed_open_edge(raw_back) {
        temp_out[idx] = 0.0;
        return;
    }
    let back = clamp(raw_back, vec2<f32>(0.0), vec2<f32>(1.0));

    let fx = clamp(back.x / params.dx - 0.5, 0.0, f32(n - 1u));
    let fy = clamp(back.y / params.dx - 0.5, 0.0, f32(n - 1u));
    let i0 = u32(floor(fx));
    let j0 = u32(floor(fy));
    let i1 = min(i0 + 1u, n - 1u);
    let j1 = min(j0 + 1u, n - 1u);

    let t00 = temp_in[j0 * n + i0];
    let t10 = temp_in[j0 * n + i1];
    let t01 = temp_in[j1 * n + i0];
    let t11 = temp_in[j1 * n + i1];
    let lo = min(min(t00, t10), min(t01, t11));
    let hi = max(max(t00, t10), max(t01, t11));

    let corr = temp_hat[idx] + 0.5 * (temp_in[idx] - temp_back[idx]);
    let advected = clamp(corr, lo, hi);

    // Mild explicit thermal diffusion (adiabatic Neumann outer walls & obstacle walls).
    let im = select(0u, gid.x - 1u, gid.x > 0u);
    let ip = min(gid.x + 1u, n - 1u);
    let jm = select(0u, gid.y - 1u, gid.y > 0u);
    let jp = min(gid.y + 1u, n - 1u);
    let tc = temp_hat[idx];
    let tl = select(temp_hat[gid.y * n + im], tc, is_solid(im, gid.y));
    let tr = select(temp_hat[gid.y * n + ip], tc, is_solid(ip, gid.y));
    let tu = select(temp_hat[jm * n + gid.x], tc, is_solid(gid.x, jm));
    let td = select(temp_hat[jp * n + gid.x], tc, is_solid(gid.x, jp));
    let lap = tl + tr + tu + td - 4.0 * tc;
    let kappa_t = 2.0e-4;
    let alpha = min(kappa_t * params.dt / (params.dx * params.dx), 0.18);
    let diffused = advected + alpha * lap;

    // Exact exponential relaxation toward ambient temperature (T = 0).
    let decay = exp(-max(params.temp_relax, 0.0) * params.dt);
    let relaxed = clamp(diffused * decay, -params.temp_max, params.temp_max);
    temp_out[idx] = select(0.0, relaxed, abs(relaxed) > 1e-6);
}
