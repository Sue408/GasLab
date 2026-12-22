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
@group(0) @binding(1) var<storage, read_write> p_field: array<f32>;
@group(0) @binding(2) var<storage, read> div_field: array<f32>;

fn rbgs_step(gid: vec3<u32>, color: u32) {
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;
    if i >= n || j >= n {
        return;
    }
    if ((i + j) & 1u) != color {
        return;
    }

    var sum_p = 0.0;
    var count = 0.0;
    if i > 0u {
        sum_p += p_field[j * n + (i - 1u)];
        count += 1.0;
    }
    if i + 1u < n {
        sum_p += p_field[j * n + (i + 1u)];
        count += 1.0;
    }
    if j > 0u {
        sum_p += p_field[(j - 1u) * n + i];
        count += 1.0;
    }
    if j + 1u < n {
        sum_p += p_field[(j + 1u) * n + i];
        count += 1.0;
    }

    let idx = j * n + i;
    let rhs = (params.dx * params.dx / params.dt) * div_field[idx];
    let gs = (sum_p - rhs) / count;
    // Near-optimal Red-Black SOR weight strictly below 2D Neumann omega_opt.
    let omega = min(1.90, 2.0 / (1.0 + 3.14159265 / f32(n)));
    p_field[idx] = mix(p_field[idx], gs, omega);
}

@compute @workgroup_size(16, 16)
fn rbgs_red(@builtin(global_invocation_id) gid: vec3<u32>) {
    rbgs_step(gid, 0u);
}

@compute @workgroup_size(16, 16)
fn rbgs_black(@builtin(global_invocation_id) gid: vec3<u32>) {
    rbgs_step(gid, 1u);
}
