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
    bc_packed: u32,
    inflow_speed: f32,
};

const FULL_SOLID: f32 = 0.98;

fn bc_left() -> u32 { return params.bc_packed & 3u; }
fn bc_right() -> u32 { return (params.bc_packed >> 2u) & 3u; }
fn bc_top() -> u32 { return (params.bc_packed >> 4u) & 3u; }
fn bc_bottom() -> u32 { return (params.bc_packed >> 6u) & 3u; }

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> u_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> u_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_out: array<f32>;
@group(0) @binding(5) var<storage, read> solid_fraction: array<f32>;

fn is_solid_cell(i: u32, j: u32) -> bool {
    return solid_fraction[j * params.vel_n + i] >= FULL_SOLID;
}

fn is_solid_pos(pos: vec2<f32>) -> bool {
    let n = params.vel_n;
    let i = min(u32(floor(clamp(pos.x, 0.0, 0.999999) * f32(n))), n - 1u);
    let j = min(u32(floor(clamp(pos.y, 0.0, 0.999999) * f32(n))), n - 1u);
    return is_solid_cell(i, j);
}

fn sample_u(pos: vec2<f32>) -> f32 {
    let n = params.vel_n;
    let fx = clamp(pos.x / params.dx, 0.0, f32(n));
    let fy = clamp(pos.y / params.dx - 0.5, 0.0, f32(n - 1u));

    let i0 = u32(floor(fx));
    let j0 = u32(floor(fy));
    let i1 = min(i0 + 1u, n);
    let j1 = min(j0 + 1u, n - 1u);
    let tx = fx - f32(i0);
    let ty = fy - f32(j0);

    let stride = n + 1u;
    let u00 = u_in[j0 * stride + i0];
    let u10 = u_in[j0 * stride + i1];
    let u01 = u_in[j1 * stride + i0];
    let u11 = u_in[j1 * stride + i1];

    return mix(mix(u00, u10, tx), mix(u01, u11, tx), ty);
}

fn sample_v(pos: vec2<f32>) -> f32 {
    let n = params.vel_n;
    let fx = clamp(pos.x / params.dx - 0.5, 0.0, f32(n - 1u));
    let fy = clamp(pos.y / params.dx, 0.0, f32(n));

    let i0 = u32(floor(fx));
    let j0 = u32(floor(fy));
    let i1 = min(i0 + 1u, n - 1u);
    let j1 = min(j0 + 1u, n);
    let tx = fx - f32(i0);
    let ty = fy - f32(j0);

    let v00 = v_in[j0 * n + i0];
    let v10 = v_in[j0 * n + i1];
    let v01 = v_in[j1 * n + i0];
    let v11 = v_in[j1 * n + i1];

    return mix(mix(v00, v10, tx), mix(v01, v11, tx), ty);
}

fn sample_vel(pos: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(sample_u(pos), sample_v(pos));
}

fn trace_fluid_raw(pos: vec2<f32>) -> vec2<f32> {
    let v0 = sample_vel(pos);
    let mid_raw = pos - 0.5 * params.dt * v0;
    let mid = clamp(mid_raw, vec2<f32>(0.0), vec2<f32>(1.0));
    if is_solid_pos(mid) {
        return pos;
    }
    let vm = sample_vel(mid);
    let back_raw = pos - params.dt * vm;
    let back = clamp(back_raw, vec2<f32>(0.0), vec2<f32>(1.0));
    if is_solid_pos(back) {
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
    if i == 0u {
        if is_solid_cell(0u, j) || bc_left() == 0u {
            u_out[idx] = 0.0;
            return;
        }
        if bc_left() == 1u {
            u_out[idx] = params.inflow_speed;
            return;
        }
    } else if i == n {
        if is_solid_cell(n - 1u, j) || bc_right() == 0u {
            u_out[idx] = 0.0;
            return;
        }
        if bc_right() == 1u {
            u_out[idx] = -params.inflow_speed;
            return;
        }
    } else if is_solid_cell(i - 1u, j) || is_solid_cell(i, j) {
        u_out[idx] = 0.0;
        return;
    }

    let pos = vec2<f32>(f32(i) * params.dx, (f32(j) + 0.5) * params.dx);
    let raw = trace_fluid_raw(pos);
    if raw.x < 0.0 && bc_left() == 1u {
        u_out[idx] = params.inflow_speed;
    } else if raw.x > 1.0 && bc_right() == 1u {
        u_out[idx] = -params.inflow_speed;
    } else if (raw.y < 0.0 && bc_top() == 1u) || (raw.y > 1.0 && bc_bottom() == 1u) {
        u_out[idx] = 0.0;
    } else {
        u_out[idx] = sample_u(clamp(raw, vec2<f32>(0.0), vec2<f32>(1.0)));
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
    if j == 0u {
        if is_solid_cell(i, 0u) || bc_top() == 0u {
            v_out[idx] = 0.0;
            return;
        }
        if bc_top() == 1u {
            v_out[idx] = params.inflow_speed;
            return;
        }
    } else if j == n {
        if is_solid_cell(i, n - 1u) || bc_bottom() == 0u {
            v_out[idx] = 0.0;
            return;
        }
        if bc_bottom() == 1u {
            v_out[idx] = -params.inflow_speed;
            return;
        }
    } else if is_solid_cell(i, j - 1u) || is_solid_cell(i, j) {
        v_out[idx] = 0.0;
        return;
    }

    let pos = vec2<f32>((f32(i) + 0.5) * params.dx, f32(j) * params.dx);
    let raw = trace_fluid_raw(pos);
    if raw.y < 0.0 && bc_top() == 1u {
        v_out[idx] = params.inflow_speed;
    } else if raw.y > 1.0 && bc_bottom() == 1u {
        v_out[idx] = -params.inflow_speed;
    } else if (raw.x < 0.0 && bc_left() == 1u) || (raw.x > 1.0 && bc_right() == 1u) {
        v_out[idx] = 0.0;
    } else {
        v_out[idx] = sample_v(clamp(raw, vec2<f32>(0.0), vec2<f32>(1.0)));
    }
}
