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


// Pass 2: Read-only hat bindings guarantee explicit hardware RAW/WAR barriers around u_out / v_out.
@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> u_field: array<f32>;
@group(0) @binding(2) var<storage, read> v_field: array<f32>;
@group(0) @binding(3) var<storage, read> u_hat: array<f32>;
@group(0) @binding(4) var<storage, read> v_hat: array<f32>;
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
    let r0 = u_hat[sy.i0 * stride + sx.i0] * sx.w0 + u_hat[sy.i0 * stride + sx.i1] * sx.w1;
    let r1 = u_hat[sy.i1 * stride + sx.i0] * sx.w0 + u_hat[sy.i1 * stride + sx.i1] * sx.w1;
    return r0 * sy.w0 + r1 * sy.w1;
}

fn sample_v_hat_rel(rel: vec2<f32>) -> f32 {
    let n = params.vel_n;
    let sx = sym_cell_span(rel.x * f32(n), n);
    let sy = sym_face_span(rel.y * f32(n), n);
    let r0 = v_hat[sy.i0 * n + sx.i0] * sx.w0 + v_hat[sy.i0 * n + sx.i1] * sx.w1;
    let r1 = v_hat[sy.i1 * n + sx.i0] * sx.w0 + v_hat[sy.i1 * n + sx.i1] * sx.w1;
    return r0 * sy.w0 + r1 * sy.w1;
}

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
