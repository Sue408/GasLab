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

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> u_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> u_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_out: array<f32>;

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

@compute @workgroup_size(16, 16)
fn advect_u(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;
    if i > n || j >= n {
        return;
    }
    let idx = j * (n + 1u) + i;
    if i == 0u || i == n {
        u_out[idx] = 0.0;
        return;
    }

    let pos = vec2<f32>(f32(i) * params.dx, (f32(j) + 0.5) * params.dx);
    let v0 = sample_vel(pos);
    let mid = clamp(pos - 0.5 * params.dt * v0, vec2<f32>(0.0), vec2<f32>(1.0));
    let vm = sample_vel(mid);
    let back = clamp(pos - params.dt * vm, vec2<f32>(0.0), vec2<f32>(1.0));
    u_out[idx] = sample_u(back);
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
    if j == 0u || j == n {
        v_out[idx] = 0.0;
        return;
    }

    let pos = vec2<f32>((f32(i) + 0.5) * params.dx, f32(j) * params.dx);
    let v0 = sample_vel(pos);
    let mid = clamp(pos - 0.5 * params.dt * v0, vec2<f32>(0.0), vec2<f32>(1.0));
    let vm = sample_vel(mid);
    let back = clamp(pos - params.dt * vm, vec2<f32>(0.0), vec2<f32>(1.0));
    v_out[idx] = sample_v(back);
}
