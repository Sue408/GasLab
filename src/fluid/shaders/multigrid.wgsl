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

struct MgLevelParams {
    n_fine: u32,
    n_coarse: u32,
    omega: f32,
    bc_packed: u32,
};

const FULL_SOLID: f32 = 0.98;
const DIAG_EPS: f32 = 1e-6;

fn open_dirichlet_diag(i: u32, j: u32, n: u32, bc: u32) -> f32 {
    // Face-centered Dirichlet p = 0 on outer boundary -> w_dir = 2.0 at every MG level.
    var extra = 0.0;
    if i == 0u && (bc & 3u) == 2u { extra += 2.0; }
    if i + 1u == n && ((bc >> 2u) & 3u) == 2u { extra += 2.0; }
    if j == 0u && ((bc >> 4u) & 3u) == 2u { extra += 2.0; }
    if j + 1u == n && ((bc >> 6u) & 3u) == 2u { extra += 2.0; }
    return extra;
}

// --- Group 0: Init finest level from div + solid_fraction ---
@group(0) @binding(0) var<uniform> sim_params: SimParams;
@group(0) @binding(1) var<storage, read> div_field: array<f32>;
@group(0) @binding(2) var<storage, read> solid_fraction: array<f32>;
@group(0) @binding(3) var<storage, read_write> rhs_finest: array<f32>;
@group(0) @binding(4) var<storage, read_write> faces_finest: array<vec2<f32>>;

fn is_solid_fine(i: u32, j: u32, n: u32) -> bool {
    return solid_fraction[j * n + i] >= FULL_SOLID;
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

    // Average boundary face conductances of the 2x2 block:
    // - Keeps 1-cell narrow slits open (0.5 > 0)
    // - Seals any 1-cell thin wall (both sides zero -> 0.0)
    // - Preserves exact 2D Laplacian scaling with sum-restriction R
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

// --- Group 0: Red-Black smoother on a single level ---
@group(0) @binding(1) var<storage, read_write> x_lvl: array<f32>;
@group(0) @binding(2) var<storage, read> rhs_lvl: array<f32>;
@group(0) @binding(3) var<storage, read> faces_lvl: array<vec2<f32>>;

fn smooth_color(gid: vec3<u32>, color: u32) {
    let n = lvl.n_fine;
    let i = gid.x;
    let j = gid.y;
    if i >= n || j >= n || ((i + j) & 1u) != color {
        return;
    }

    let idx = j * n + i;
    let f_self = faces_lvl[idx];
    let wr = f_self.x;
    let wd = f_self.y;
    let wl = select(0.0, faces_lvl[idx - 1u].x, i > 0u);
    let wu = select(0.0, faces_lvl[idx - n].y, j > 0u);
    let interior_diag = wl + wr + wu + wd;
    if interior_diag < DIAG_EPS {
        x_lvl[idx] = 0.0;
        return;
    }
    let diag = interior_diag + open_dirichlet_diag(i, j, n, lvl.bc_packed);

    var sum_nb = 0.0;
    if wl > 0.0 {
        sum_nb += wl * x_lvl[idx - 1u];
    }
    if wr > 0.0 {
        sum_nb += wr * x_lvl[idx + 1u];
    }
    if wu > 0.0 {
        sum_nb += wu * x_lvl[idx - n];
    }
    if wd > 0.0 {
        sum_nb += wd * x_lvl[idx + n];
    }

    let gs = (sum_nb + rhs_lvl[idx]) / diag;
    x_lvl[idx] = mix(x_lvl[idx], gs, lvl.omega);
}

@compute @workgroup_size(8, 8)
fn mg_smooth_red(@builtin(global_invocation_id) gid: vec3<u32>) {
    smooth_color(gid, 0u);
}

@compute @workgroup_size(8, 8)
fn mg_smooth_black(@builtin(global_invocation_id) gid: vec3<u32>) {
    smooth_color(gid, 1u);
}

var<workgroup> sh_x: array<f32, 16>;
var<workgroup> sh_rhs: array<f32, 16>;
var<workgroup> sh_faces: array<vec2<f32>, 16>;

// Solves the 4x4 coarsest grid in a single workgroup dispatch (replaces 48 barriers per V-cycle).
@compute @workgroup_size(4, 4)
fn mg_solve_coarsest(@builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lid.x;
    let j = lid.y;
    let idx = j * 4u + i;
    sh_x[idx] = x_lvl[idx];
    sh_rhs[idx] = rhs_lvl[idx];
    sh_faces[idx] = faces_lvl[idx];
    workgroupBarrier();

    let f_self = sh_faces[idx];
    let wr = f_self.x;
    let wd = f_self.y;
    let wl = select(0.0, sh_faces[idx - 1u].x, i > 0u);
    let wu = select(0.0, sh_faces[idx - 4u].y, j > 0u);
    let interior_diag = wl + wr + wu + wd;
    let diag = select(0.0, interior_diag + open_dirichlet_diag(i, j, 4u, lvl.bc_packed), interior_diag >= DIAG_EPS);
    let my_color = (i + j) & 1u;

    for (var iter = 0u; iter < 24u; iter += 1u) {
        for (var color = 0u; color < 2u; color += 1u) {
            if my_color == color {
                if diag < DIAG_EPS {
                    sh_x[idx] = 0.0;
                } else {
                    var sum_nb = 0.0;
                    if wl > 0.0 { sum_nb += wl * sh_x[idx - 1u]; }
                    if wr > 0.0 { sum_nb += wr * sh_x[idx + 1u]; }
                    if wu > 0.0 { sum_nb += wu * sh_x[idx - 4u]; }
                    if wd > 0.0 { sum_nb += wd * sh_x[idx + 4u]; }
                    let gs = (sum_nb + sh_rhs[idx]) / diag;
                    sh_x[idx] = mix(sh_x[idx], gs, lvl.omega);
                }
            }
            workgroupBarrier();
        }
    }

    x_lvl[idx] = sh_x[idx];
}

// --- Group 0: Compute residual r = b - A*x ---
@group(0) @binding(1) var<storage, read> x_res_in: array<f32>;
@group(0) @binding(2) var<storage, read> rhs_res_in: array<f32>;
@group(0) @binding(3) var<storage, read> faces_res_in: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> res_out: array<f32>;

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
    let interior_diag = wl + wr + wu + wd;
    if interior_diag < DIAG_EPS {
        res_out[idx] = 0.0;
        return;
    }
    let diag = interior_diag + open_dirichlet_diag(i, j, n, lvl.bc_packed);

    var sum_nb = 0.0;
    if wl > 0.0 {
        sum_nb += wl * x_res_in[idx - 1u];
    }
    if wr > 0.0 {
        sum_nb += wr * x_res_in[idx + 1u];
    }
    if wu > 0.0 {
        sum_nb += wu * x_res_in[idx - n];
    }
    if wd > 0.0 {
        sum_nb += wd * x_res_in[idx + n];
    }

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
    rhs_coarse[c_idx] = r00 + r10 + r01 + r11;
    x_coarse_zero[c_idx] = 0.0;
}

// --- Group 0: Face-masked bilinear prolongation and correction addition ---
@group(0) @binding(1) var<storage, read_write> x_fine_prol: array<f32>;
@group(0) @binding(2) var<storage, read> x_coarse_prol: array<f32>;
@group(0) @binding(3) var<storage, read> faces_fine_prol: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> faces_coarse_prol: array<vec2<f32>>;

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
        + select(0.0, faces_fine_prol[f_idx - nf].y, fj > 0u);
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
        ci == 0u && (lvl.bc_packed & 3u) == 2u,
        ci + 1u == nc && ((lvl.bc_packed >> 2u) & 3u) == 2u,
        go_right,
    );
    let dir_y = select(
        cj == 0u && ((lvl.bc_packed >> 4u) & 3u) == 2u,
        cj + 1u == nc && ((lvl.bc_packed >> 6u) & 3u) == 2u,
        go_down,
    );

    var val = 9.0 * x00;
    var w_sum = 9.0;

    if open_x {
        val += 3.0 * x_coarse_prol[cj * nc + ni];
        w_sum += 3.0;
    } else if dir_x {
        val += 3.0 * (-x00);
        w_sum += 3.0;
    }
    if open_y {
        val += 3.0 * x_coarse_prol[nj * nc + ci];
        w_sum += 3.0;
    } else if dir_y {
        val += 3.0 * (-x00);
        w_sum += 3.0;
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
