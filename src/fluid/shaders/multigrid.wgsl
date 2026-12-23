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

struct MgLevelParams {
    n_fine: u32,
    n_coarse: u32,
    omega: f32,
    _pad: u32,
};

struct BoundaryUniform {
    flags: u32,
    hover_meta: u32,
    selected_meta: u32,
    _pad: u32,
    overlay_ranges: vec4<f32>,
    bins: array<vec4<f32>, 64>,
};

const DIAG_EPS: f32 = 1e-6;

// --- Group 0: Init finest level from div + solid_fraction ---
@group(0) @binding(0) var<uniform> sim_params: SimParams;
@group(0) @binding(1) var<storage, read> div_field: array<f32>;
@group(0) @binding(2) var<storage, read> solid_fraction: array<f32>;
@group(0) @binding(3) var<storage, read_write> rhs_finest: array<f32>;
@group(0) @binding(4) var<storage, read_write> faces_finest: array<vec2<f32>>;

fn is_solid_fine(i: u32, j: u32, n: u32) -> bool {
    return solid_fraction[j * n + i] >= sim_params.full_solid;
}

@compute @workgroup_size(8, 8)
fn mg_init_finest(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sim_params.vel_n;
    let i = gid.x;
    let j = gid.y;
    if i >= n || j >= n {
        return;
    }
    let idx = j * n + i;
    let solid_c = is_solid_fine(i, j, n);
    if solid_c {
        rhs_finest[idx] = 0.0;
        faces_finest[idx] = vec2<f32>(0.0, 0.0);
        return;
    }

    // Solve A * p = b where (A p)_i = diag * p_i - sum(w_nb * p_nb), b = -(dx^2 / dt) * div
    rhs_finest[idx] = -(sim_params.dx * sim_params.dx / sim_params.dt) * div_field[idx];
    let wx = select(0.0, 1.0, i + 1u < n && !is_solid_fine(i + 1u, j, n));
    let wy = select(0.0, 1.0, j + 1u < n && !is_solid_fine(i, j + 1u, n));
    faces_finest[idx] = vec2<f32>(wx, wy);
}

// --- Group 0: Coarsen face openness weights (fine -> coarse) ---
@group(0) @binding(0) var<uniform> lvl: MgLevelParams;
@group(0) @binding(1) var<storage, read> faces_in: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> faces_out: array<vec2<f32>>;

@compute @workgroup_size(8, 8)
fn mg_coarsen_faces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nc = lvl.n_coarse;
    let nf = lvl.n_fine;
    let ci = gid.x;
    let cj = gid.y;
    if ci >= nc || cj >= nc {
        return;
    }

    let fi = ci * 2u;
    let fj = cj * 2u;

    // Average boundary face conductances of the 2x2 block.
    let wx = select(
        0.0,
        0.5 * (faces_in[fj * nf + (fi + 1u)].x + faces_in[(fj + 1u) * nf + (fi + 1u)].x),
        ci + 1u < nc,
    );
    let wy = select(
        0.0,
        0.5 * (faces_in[(fj + 1u) * nf + fi].y + faces_in[(fj + 1u) * nf + (fi + 1u)].y),
        cj + 1u < nc,
    );
    faces_out[cj * nc + ci] = vec2<f32>(wx, wy);
}

// --- Group 0: Symmetric Weighted-Jacobi smoother on a single level ---
@group(0) @binding(1) var<storage, read> x_lvl_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> x_lvl_out: array<f32>;
@group(0) @binding(3) var<storage, read> rhs_lvl: array<f32>;
@group(0) @binding(4) var<storage, read> faces_lvl: array<vec2<f32>>;
@group(0) @binding(5) var<uniform> bc_smooth: BoundaryUniform;

fn edge_open_frac_smooth(edge: u32, cell_idx: u32, n: u32) -> f32 {
    if n >= 64u {
        let k = min((cell_idx * 64u) / n, 63u);
        return select(0.0, 1.0, bc_smooth.bins[k][edge] < 0.0);
    }
    let span = 64u / n;
    let k0 = cell_idx * span;
    var open = 0u;
    for (var d = 0u; d < span; d += 1u) {
        if bc_smooth.bins[k0 + d][edge] < 0.0 {
            open += 1u;
        }
    }
    return f32(open) / f32(span);
}

fn open_diag_smooth(i: u32, j: u32, n: u32) -> f32 {
    if (bc_smooth.flags & 1u) == 0u {
        return 0.0;
    }
    var extra = 0.0;
    if i == 0u { extra += 2.0 * edge_open_frac_smooth(0u, j, n); }
    if i + 1u == n { extra += 2.0 * edge_open_frac_smooth(1u, j, n); }
    if j == 0u { extra += 2.0 * edge_open_frac_smooth(2u, i, n); }
    if j + 1u == n { extra += 2.0 * edge_open_frac_smooth(3u, i, n); }
    return extra;
}

@compute @workgroup_size(8, 8)
fn mg_smooth_jacobi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = lvl.n_fine;
    let i = gid.x;
    let j = gid.y;
    if i >= n || j >= n {
        return;
    }

    let idx = j * n + i;
    let f_self = faces_lvl[idx];
    let wr = f_self.x;
    let wd = f_self.y;
    let wl = select(0.0, faces_lvl[idx - 1u].x, i > 0u);
    let wu = select(0.0, faces_lvl[idx - n].y, j > 0u);
    let interior_diag = (wl + wr) + (wu + wd);
    let diag = interior_diag + open_diag_smooth(i, j, n);
    if diag < DIAG_EPS {
        x_lvl_out[idx] = 0.0;
        return;
    }

    var xl = 0.0;
    var xr = 0.0;
    var xu = 0.0;
    var xd = 0.0;
    if wl > 0.0 { xl = wl * x_lvl_in[idx - 1u]; }
    if wr > 0.0 { xr = wr * x_lvl_in[idx + 1u]; }
    if wu > 0.0 { xu = wu * x_lvl_in[idx - n]; }
    if wd > 0.0 { xd = wd * x_lvl_in[idx + n]; }

    let sum_nb = (xl + xr) + (xu + xd);
    let jac = (sum_nb + rhs_lvl[idx]) / diag;
    let cur = x_lvl_in[idx];
    x_lvl_out[idx] = cur * (1.0 - lvl.omega) + jac * lvl.omega;
}

// --- Group 0: Symmetric coarsest 16x16 solver (single workgroup, shared memory) ---
@group(0) @binding(1) var<storage, read_write> x_coarse_rw: array<f32>;
@group(0) @binding(2) var<storage, read> rhs_coarse_in: array<f32>;
@group(0) @binding(3) var<storage, read> faces_coarse_in: array<vec2<f32>>;
@group(0) @binding(4) var<uniform> bc_coarse: BoundaryUniform;

fn edge_open_frac_coarse(edge: u32, cell_idx: u32) -> f32 {
    let k0 = cell_idx * 4u;
    var open = 0u;
    for (var d = 0u; d < 4u; d += 1u) {
        if bc_coarse.bins[k0 + d][edge] < 0.0 {
            open += 1u;
        }
    }
    return f32(open) / 4.0;
}

var<workgroup> sh_x0: array<f32, 256>;
var<workgroup> sh_x1: array<f32, 256>;
var<workgroup> sh_rhs: array<f32, 256>;
var<workgroup> sh_faces: array<vec2<f32>, 256>;

@compute @workgroup_size(16, 16)
fn mg_solve_coarsest(@builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lid.x;
    let j = lid.y;
    let idx = j * 16u + i;
    sh_x0[idx] = x_coarse_rw[idx];
    sh_rhs[idx] = rhs_coarse_in[idx];
    sh_faces[idx] = faces_coarse_in[idx];
    workgroupBarrier();

    let f_self = sh_faces[idx];
    let wr = f_self.x;
    let wd = f_self.y;
    let wl = select(0.0, sh_faces[idx - 1u].x, i > 0u);
    let wu = select(0.0, sh_faces[idx - 16u].y, j > 0u);
    let interior_diag = (wl + wr) + (wu + wd);
    var extra = 0.0;
    if (bc_coarse.flags & 1u) != 0u {
        if i == 0u { extra += 2.0 * edge_open_frac_coarse(0u, j); }
        if i == 15u { extra += 2.0 * edge_open_frac_coarse(1u, j); }
        if j == 0u { extra += 2.0 * edge_open_frac_coarse(2u, i); }
        if j == 15u { extra += 2.0 * edge_open_frac_coarse(3u, i); }
    }
    let total_diag = interior_diag + extra;
    let diag = select(0.0, total_diag, total_diag >= DIAG_EPS);
    let w = lvl.omega;
    let one_m_w = 1.0 - w;

    for (var pair = 0u; pair < 256u; pair += 1u) {
        if diag < DIAG_EPS {
            sh_x1[idx] = 0.0;
        } else {
            var xl = 0.0;
            var xr = 0.0;
            var xu = 0.0;
            var xd = 0.0;
            if wl > 0.0 { xl = wl * sh_x0[idx - 1u]; }
            if wr > 0.0 { xr = wr * sh_x0[idx + 1u]; }
            if wu > 0.0 { xu = wu * sh_x0[idx - 16u]; }
            if wd > 0.0 { xd = wd * sh_x0[idx + 16u]; }
            let jac = (((xl + xr) + (xu + xd)) + sh_rhs[idx]) / diag;
            sh_x1[idx] = sh_x0[idx] * one_m_w + jac * w;
        }
        workgroupBarrier();

        if diag < DIAG_EPS {
            sh_x0[idx] = 0.0;
        } else {
            var xl = 0.0;
            var xr = 0.0;
            var xu = 0.0;
            var xd = 0.0;
            if wl > 0.0 { xl = wl * sh_x1[idx - 1u]; }
            if wr > 0.0 { xr = wr * sh_x1[idx + 1u]; }
            if wu > 0.0 { xu = wu * sh_x1[idx - 16u]; }
            if wd > 0.0 { xd = wd * sh_x1[idx + 16u]; }
            let jac = (((xl + xr) + (xu + xd)) + sh_rhs[idx]) / diag;
            sh_x0[idx] = sh_x1[idx] * one_m_w + jac * w;
        }
        workgroupBarrier();
    }

    x_coarse_rw[idx] = sh_x0[idx];
}

// --- Group 0: Compute residual r = b - A*x ---
@group(0) @binding(1) var<storage, read> x_res_in: array<f32>;
@group(0) @binding(2) var<storage, read> rhs_res_in: array<f32>;
@group(0) @binding(3) var<storage, read> faces_res_in: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> res_out: array<f32>;
@group(0) @binding(5) var<uniform> bc_res: BoundaryUniform;

fn edge_open_frac_res(edge: u32, cell_idx: u32, n: u32) -> f32 {
    if n >= 64u {
        let k = min((cell_idx * 64u) / n, 63u);
        return select(0.0, 1.0, bc_res.bins[k][edge] < 0.0);
    }
    let span = 64u / n;
    let k0 = cell_idx * span;
    var open = 0u;
    for (var d = 0u; d < span; d += 1u) {
        if bc_res.bins[k0 + d][edge] < 0.0 {
            open += 1u;
        }
    }
    return f32(open) / f32(span);
}

@compute @workgroup_size(8, 8)
fn mg_compute_residual(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = lvl.n_fine;
    let i = gid.x;
    let j = gid.y;
    if i >= n || j >= n {
        return;
    }
    let idx = j * n + i;
    let f_self = faces_res_in[idx];
    let wr = f_self.x;
    let wd = f_self.y;
    let wl = select(0.0, faces_res_in[idx - 1u].x, i > 0u);
    let wu = select(0.0, faces_res_in[idx - n].y, j > 0u);
    let interior_diag = (wl + wr) + (wu + wd);
    var extra = 0.0;
    if (bc_res.flags & 1u) != 0u {
        if i == 0u { extra += 2.0 * edge_open_frac_res(0u, j, n); }
        if i + 1u == n { extra += 2.0 * edge_open_frac_res(1u, j, n); }
        if j == 0u { extra += 2.0 * edge_open_frac_res(2u, i, n); }
        if j + 1u == n { extra += 2.0 * edge_open_frac_res(3u, i, n); }
    }
    let diag = interior_diag + extra;
    if diag < DIAG_EPS {
        res_out[idx] = 0.0;
        return;
    }

    var xl = 0.0;
    var xr = 0.0;
    var xu = 0.0;
    var xd = 0.0;
    if wl > 0.0 { xl = wl * x_res_in[idx - 1u]; }
    if wr > 0.0 { xr = wr * x_res_in[idx + 1u]; }
    if wu > 0.0 { xu = wu * x_res_in[idx - n]; }
    if wd > 0.0 { xd = wd * x_res_in[idx + n]; }
    let sum_nb = (xl + xr) + (xu + xd);

    res_out[idx] = rhs_res_in[idx] - (diag * x_res_in[idx] - sum_nb);
}

// --- Group 0: Restrict residual (2x2 sum) and zero coarse guess x_coarse ---
@group(0) @binding(1) var<storage, read> res_fine: array<f32>;
@group(0) @binding(2) var<storage, read_write> rhs_coarse: array<f32>;
@group(0) @binding(3) var<storage, read_write> x_coarse_zero: array<f32>;

@compute @workgroup_size(8, 8)
fn mg_restrict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nc = lvl.n_coarse;
    let nf = lvl.n_fine;
    let ci = gid.x;
    let cj = gid.y;
    if ci >= nc || cj >= nc {
        return;
    }
    let fi = ci * 2u;
    let fj = cj * 2u;
    let r00 = res_fine[fj * nf + fi];
    let r10 = res_fine[fj * nf + fi + 1u];
    let r01 = res_fine[(fj + 1u) * nf + fi];
    let r11 = res_fine[(fj + 1u) * nf + fi + 1u];

    let c_idx = cj * nc + ci;
    rhs_coarse[c_idx] = (r00 + r10) + (r01 + r11);
    x_coarse_zero[c_idx] = 0.0;
}

// --- Group 0: Face-masked bilinear prolongation and correction addition ---
@group(0) @binding(1) var<storage, read_write> x_fine_prol: array<f32>;
@group(0) @binding(2) var<storage, read> x_coarse_prol: array<f32>;
@group(0) @binding(3) var<storage, read> faces_fine_prol: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> faces_coarse_prol: array<vec2<f32>>;
@group(0) @binding(5) var<uniform> bc_prol: BoundaryUniform;

fn edge_open_frac_prol(edge: u32, cell_idx: u32, n: u32) -> f32 {
    if (bc_prol.flags & 1u) == 0u {
        return 0.0;
    }
    if n >= 64u {
        let k = min((cell_idx * 64u) / n, 63u);
        return select(0.0, 1.0, bc_prol.bins[k][edge] < 0.0);
    }
    let span = 64u / n;
    let k0 = cell_idx * span;
    var open = 0u;
    for (var d = 0u; d < span; d += 1u) {
        if bc_prol.bins[k0 + d][edge] < 0.0 {
            open += 1u;
        }
    }
    return f32(open) / f32(span);
}

@compute @workgroup_size(8, 8)
fn mg_prolongate_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nf = lvl.n_fine;
    let nc = lvl.n_coarse;
    let fi = gid.x;
    let fj = gid.y;
    if fi >= nf || fj >= nf {
        return;
    }

    let f_idx = fj * nf + fi;
    let f_self = faces_fine_prol[f_idx];
    let f_diag = f_self.x
        + f_self.y
        + select(0.0, faces_fine_prol[f_idx - 1u].x, fi > 0u)
        + select(0.0, faces_fine_prol[f_idx - nf].y, fj > 0u)
        + select(0.0, 2.0 * edge_open_frac_prol(0u, fj, nf), fi == 0u)
        + select(0.0, 2.0 * edge_open_frac_prol(1u, fj, nf), fi + 1u == nf)
        + select(0.0, 2.0 * edge_open_frac_prol(2u, fi, nf), fj == 0u)
        + select(0.0, 2.0 * edge_open_frac_prol(3u, fi, nf), fj + 1u == nf);
    if f_diag < DIAG_EPS {
        x_fine_prol[f_idx] = 0.0;
        return;
    }

    let ci = fi >> 1u;
    let cj = fj >> 1u;
    let c_idx = cj * nc + ci;
    let x00 = x_coarse_prol[c_idx];

    let go_right = (fi & 1u) != 0u;
    let go_down = (fj & 1u) != 0u;

    let open_x = select(
        ci > 0u && faces_coarse_prol[c_idx - 1u].x > DIAG_EPS,
        ci + 1u < nc && faces_coarse_prol[c_idx].x > DIAG_EPS,
        go_right,
    );
    let open_y = select(
        cj > 0u && faces_coarse_prol[c_idx - nc].y > DIAG_EPS,
        cj + 1u < nc && faces_coarse_prol[c_idx].y > DIAG_EPS,
        go_down,
    );

    let ni = select(select(ci, ci - 1u, ci > 0u), min(ci + 1u, nc - 1u), go_right);
    let nj = select(select(cj, cj - 1u, cj > 0u), min(cj + 1u, nc - 1u), go_down);

    let dir_x = select(
        select(0.0, edge_open_frac_prol(0u, cj, nc), ci == 0u),
        select(0.0, edge_open_frac_prol(1u, cj, nc), ci + 1u == nc),
        go_right,
    );
    let dir_y = select(
        select(0.0, edge_open_frac_prol(2u, ci, nc), cj == 0u),
        select(0.0, edge_open_frac_prol(3u, ci, nc), cj + 1u == nc),
        go_down,
    );

    var val = 9.0 * x00;
    var w_sum = 9.0;

    if open_x {
        val += 3.0 * x_coarse_prol[cj * nc + ni];
        w_sum += 3.0;
    } else if dir_x > 0.0 {
        val += (3.0 * dir_x) * (-x00);
        w_sum += 3.0 * dir_x;
    }
    if open_y {
        val += 3.0 * x_coarse_prol[nj * nc + ci];
        w_sum += 3.0;
    } else if dir_y > 0.0 {
        val += (3.0 * dir_y) * (-x00);
        w_sum += 3.0 * dir_y;
    }
    if open_x && open_y {
        // Also verify connectivity from the axial neighbors into the diagonal cell
        let diag_open_from_x = select(
            faces_coarse_prol[nj * nc + ni].y > DIAG_EPS,
            faces_coarse_prol[cj * nc + ni].y > DIAG_EPS,
            go_down,
        );
        let diag_open_from_y = select(
            faces_coarse_prol[nj * nc + ni].x > DIAG_EPS,
            faces_coarse_prol[nj * nc + ci].x > DIAG_EPS,
            go_right,
        );
        if diag_open_from_x || diag_open_from_y {
            val += x_coarse_prol[nj * nc + ni];
            w_sum += 1.0;
        }
    }

    x_fine_prol[f_idx] += val / w_sum;
}
