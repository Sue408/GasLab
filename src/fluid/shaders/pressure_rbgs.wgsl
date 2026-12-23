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
@group(0) @binding(1) var<storage, read_write> p_field: array<f32>;
@group(0) @binding(2) var<storage, read> div_field: array<f32>;
@group(0) @binding(3) var<storage, read> solid_fraction: array<f32>;
@group(0) @binding(4) var<uniform> bc: BoundaryUniform;

fn is_outflow(edge: u32, cell_idx: u32, n: u32) -> bool {
    let k = min((cell_idx * 64u) / n, 63u);
    return bc.bins[k][edge] < 0.0;
}

fn is_solid(i: u32, j: u32) -> bool {
    return solid_fraction[j * params.vel_n + i] >= params.full_solid;
}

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

    let idx = j * n + i;
    if is_solid(i, j) {
        p_field[idx] = 0.0;
        return;
    }

    var pl = 0.0;
    var pr = 0.0;
    var pu = 0.0;
    var pd = 0.0;
    var count = 0.0;
    if i > 0u && !is_solid(i - 1u, j) {
        pl = p_field[j * n + (i - 1u)];
        count += 1.0;
    }
    if i + 1u < n && !is_solid(i + 1u, j) {
        pr = p_field[j * n + (i + 1u)];
        count += 1.0;
    }
    if j > 0u && !is_solid(i, j - 1u) {
        pu = p_field[(j - 1u) * n + i];
        count += 1.0;
    }
    if j + 1u < n && !is_solid(i, j + 1u) {
        pd = p_field[(j + 1u) * n + i];
        count += 1.0;
    }
    let sum_p = (pl + pr) + (pu + pd);
    // Open Outflow segments enforce face-centered Dirichlet p = 0 (ghost p = -p_cell -> diag += 2).
    if i == 0u && is_outflow(0u, j, n) {
        count += 2.0;
    }
    if i + 1u == n && is_outflow(1u, j, n) {
        count += 2.0;
    }
    if j == 0u && is_outflow(2u, i, n) {
        count += 2.0;
    }
    if j + 1u == n && is_outflow(3u, i, n) {
        count += 2.0;
    }

    if count < 0.5 {
        p_field[idx] = 0.0;
        return;
    }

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
