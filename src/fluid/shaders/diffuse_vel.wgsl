// Symmetric implicit viscous diffusion on MAC u/v faces:
// Solves (I - nu * dt * laplacian) u^{n+1} = u_rhs using mirror-symmetric Weighted Jacobi.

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
@group(0) @binding(1) var<uniform> bc: BoundaryUniform;
@group(0) @binding(2) var<storage, read> u_in: array<f32>;
@group(0) @binding(3) var<storage, read> u_rhs: array<f32>;
@group(0) @binding(4) var<storage, read_write> u_out: array<f32>;
@group(0) @binding(5) var<storage, read> v_in: array<f32>;
@group(0) @binding(6) var<storage, read> v_rhs: array<f32>;
@group(0) @binding(7) var<storage, read_write> v_out: array<f32>;

const JACOBI_OMEGA: f32 = 0.85;

fn bc_edge_val(edge: u32, idx: u32, n: u32) -> f32 {
    let bin = min((idx * 64u) / n, 63u);
    return bc.bins[bin][edge];
}

@compute @workgroup_size(16, 16)
fn diffuse_u(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    let us = n + 1u;
    let i = gid.x;
    let j = gid.y;
    if i >= us || j >= n {
        return;
    }
    let idx = j * us + i;
    // Preserve prescribed boundary normal faces (walls, inflows, outflows).
    if i == 0u || i == n {
        u_out[idx] = u_rhs[idx];
        return;
    }

    let alpha = params.viscosity * params.dt / (params.dx * params.dx);
    let ul = u_in[j * us + (i - 1u)];
    let ur = u_in[j * us + (i + 1u)];

    // Tangential boundary condition along top/bottom walls:
    // closed wall -> no-slip ghost (-u_self); open/inflow -> zero-gradient (u_self).
    let u_self = u_in[idx];
    let ud = select(
        u_in[(j - 1u) * us + i],
        select(-u_self, u_self, bc_edge_val(2u, min(i, n - 1u), n) != 0.0),
        j == 0u,
    );
    let uu = select(
        u_in[(j + 1u) * us + i],
        select(-u_self, u_self, bc_edge_val(3u, min(i, n - 1u), n) != 0.0),
        j + 1u >= n,
    );

    // Commutative pairwise sum preserves bit-exact mirror symmetry.
    let nb = (ul + ur) + (ud + uu);
    let u_jac = (u_rhs[idx] + alpha * nb) / (1.0 + 4.0 * alpha);
    u_out[idx] = mix(u_self, u_jac, JACOBI_OMEGA);
}

@compute @workgroup_size(16, 16)
fn diffuse_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;
    if i >= n || j >= n + 1u {
        return;
    }
    let idx = j * n + i;
    if j == 0u || j == n {
        v_out[idx] = v_rhs[idx];
        return;
    }

    let alpha = params.viscosity * params.dt / (params.dx * params.dx);
    let vd = v_in[(j - 1u) * n + i];
    let vu = v_in[(j + 1u) * n + i];

    let v_self = v_in[idx];
    let vl = select(
        v_in[j * n + (i - 1u)],
        select(-v_self, v_self, bc_edge_val(0u, min(j, n - 1u), n) != 0.0),
        i == 0u,
    );
    let vr = select(
        v_in[j * n + (i + 1u)],
        select(-v_self, v_self, bc_edge_val(1u, min(j, n - 1u), n) != 0.0),
        i + 1u >= n,
    );

    let nb = (vl + vr) + (vd + vu);
    let v_jac = (v_rhs[idx] + alpha * nb) / (1.0 + 4.0 * alpha);
    v_out[idx] = mix(v_self, v_jac, JACOBI_OMEGA);
}
