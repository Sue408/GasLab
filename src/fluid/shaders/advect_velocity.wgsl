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
@group(0) @binding(5) var<storage, read> solid_fraction: array<f32>;
@group(0) @binding(6) var<uniform> bc: BoundaryUniform;

// __SYM_SAMPLE__

fn trace_fluid_rel(rel: vec2<f32>) -> vec2<f32> {
    return trace_rk2_rel(rel, params.dt);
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
