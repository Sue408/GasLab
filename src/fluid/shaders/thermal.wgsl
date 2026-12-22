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
const FUEL_MAX: f32 = 1.5;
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

fn sample_th_in(pos: vec2<f32>) -> vec2<f32> {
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
        mix(temp_in[j0 * n + i0].xy, temp_in[j0 * n + i1].xy, tx),
        mix(temp_in[j1 * n + i0].xy, temp_in[j1 * n + i1].xy, tx),
        ty,
    );
}

fn sample_th_hat(pos: vec2<f32>) -> vec2<f32> {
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
        mix(temp_hat[j0 * n + i0].xy, temp_hat[j0 * n + i1].xy, tx),
        mix(temp_hat[j1 * n + i0].xy, temp_hat[j1 * n + i1].xy, tx),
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
    let t_face = 0.5 * (temp_in[(j - 1u) * n + i].x + temp_in[j * n + i].x);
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
    let val = select(
        sample_th_in(clamp(raw_back, vec2<f32>(0.0), vec2<f32>(1.0))),
        vec2<f32>(0.0),
        crossed_open_edge(raw_back),
    );
    temp_hat[gid.y * n + gid.x] = vec4<f32>(val, 0.0, 0.0);
}

@compute @workgroup_size(16, 16)
fn temp_advect_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }
    let pos = vec2<f32>((f32(gid.x) + 0.5) * params.dx, (f32(gid.y) + 0.5) * params.dx);
    let raw_fwd = trace_rk2_raw(pos, -params.dt);
    let val = select(
        sample_th_hat(clamp(raw_fwd, vec2<f32>(0.0), vec2<f32>(1.0))),
        temp_in[gid.y * n + gid.x].xy,
        crossed_open_edge(raw_fwd),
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
    let pos = vec2<f32>((f32(gid.x) + 0.5) * params.dx, (f32(gid.y) + 0.5) * params.dx);
    let raw_back = trace_rk2_raw(pos, params.dt);
    if crossed_open_edge(raw_back) {
        temp_out[idx] = vec4<f32>(0.0);
        return;
    }
    let back = clamp(raw_back, vec2<f32>(0.0), vec2<f32>(1.0));
    let fx = clamp(back.x / params.dx - 0.5, 0.0, f32(n - 1u));
    let fy = clamp(back.y / params.dx - 0.5, 0.0, f32(n - 1u));
    let i0 = u32(floor(fx));
    let j0 = u32(floor(fy));
    let i1 = min(i0 + 1u, n - 1u);
    let j1 = min(j0 + 1u, n - 1u);

    let v00 = temp_in[j0 * n + i0].xy;
    let v10 = temp_in[j0 * n + i1].xy;
    let v01 = temp_in[j1 * n + i0].xy;
    let v11 = temp_in[j1 * n + i1].xy;
    let lo = min(min(v00, v10), min(v01, v11));
    let hi = max(max(v00, v10), max(v01, v11));

    let corr = temp_hat[idx].xy + 0.5 * (temp_in[idx].xy - temp_back[idx].xy);
    let advected = clamp(corr, lo, hi);

    // Mild explicit thermal & fuel diffusion (adiabatic Neumann walls).
    let im = select(0u, gid.x - 1u, gid.x > 0u);
    let ip = min(gid.x + 1u, n - 1u);
    let jm = select(0u, gid.y - 1u, gid.y > 0u);
    let jp = min(gid.y + 1u, n - 1u);
    let vc = temp_hat[idx].xy;
    let vl = select(temp_hat[gid.y * n + im].xy, vc, is_solid(im, gid.y));
    let vr = select(temp_hat[gid.y * n + ip].xy, vc, is_solid(ip, gid.y));
    let vu = select(temp_hat[jm * n + gid.x].xy, vc, is_solid(gid.x, jm));
    let vd = select(temp_hat[jp * n + gid.x].xy, vc, is_solid(gid.x, jp));
    let lap = vl + vr + vu + vd - 4.0 * vc;

    let inv_dx2 = 1.0 / (params.dx * params.dx);
    let alpha_t = min(2.4e-4 * params.dt * inv_dx2, 0.18);
    let alpha_f = min(4.5e-5 * params.dt * inv_dx2, 0.10);

    var t_val = advected.x + alpha_t * lap.x;
    // Dilute fuel concentration under Low-Mach thermal expansion (conservation of fuel mass: Df/Dt = -f * div(u)).
    let dil = 1.0 / (1.0 + 2.6 * max(temp_in[idx].z, 0.0) * params.dt);
    var f_val = clamp((advected.y + alpha_f * lap.y) * dil, 0.0, FUEL_MAX);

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
