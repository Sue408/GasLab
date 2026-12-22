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

struct SimStats {
    max_speed: f32,
    max_pressure: f32,
    mean_p: f32,
    max_vort: f32,
    min_temp: f32,
    max_temp: f32,
    max_smoke: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> u_field: array<f32>;
@group(0) @binding(2) var<storage, read_write> v_field: array<f32>;
@group(0) @binding(3) var<storage, read_write> p_field: array<f32>;
@group(0) @binding(4) var<storage, read_write> div_field: array<f32>;
@group(0) @binding(5) var<storage, read_write> omega_field: array<f32>;
@group(0) @binding(6) var<storage, read> stats: SimStats;

fn cell_u(i: u32, j: u32) -> f32 {
    let stride = params.vel_n + 1u;
    return 0.5 * (u_field[j * stride + i] + u_field[j * stride + i + 1u]);
}

fn cell_v(i: u32, j: u32) -> f32 {
    let n = params.vel_n;
    return 0.5 * (v_field[j * n + i] + v_field[(j + 1u) * n + i]);
}

@compute @workgroup_size(16, 16)
fn enforce_boundaries(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;
    if j < n {
        if i == 0u {
            u_field[j * (n + 1u)] = 0.0;
        } else if i == n {
            u_field[j * (n + 1u) + n] = 0.0;
        }
    }
    if i < n {
        if j == 0u {
            v_field[i] = 0.0;
        } else if j == n {
            v_field[n * n + i] = 0.0;
        }
    }
}

@compute @workgroup_size(16, 16)
fn compute_divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;
    if i >= n || j >= n {
        return;
    }
    let u_stride = n + 1u;
    let u_l = u_field[j * u_stride + i];
    let u_r = u_field[j * u_stride + i + 1u];
    let v_u = v_field[j * n + i];
    let v_d = v_field[(j + 1u) * n + i];
    div_field[j * n + i] = ((u_r - u_l) + (v_d - v_u)) / params.dx;
}

@compute @workgroup_size(16, 16)
fn subtract_gradient(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;
    let scale = params.dt / params.dx;

    if i <= n && j < n {
        let u_idx = j * (n + 1u) + i;
        if i == 0u || i == n {
            u_field[u_idx] = 0.0;
        } else {
            let p_l = p_field[j * n + (i - 1u)];
            let p_r = p_field[j * n + i];
            u_field[u_idx] -= scale * (p_r - p_l);
        }
    }

    if i < n && j <= n {
        let v_idx = j * n + i;
        if j == 0u || j == n {
            v_field[v_idx] = 0.0;
        } else {
            let p_u = p_field[(j - 1u) * n + i];
            let p_d = p_field[j * n + i];
            v_field[v_idx] -= scale * (p_d - p_u);
        }
    }
}

@compute @workgroup_size(16, 16)
fn compute_vorticity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;
    if i >= n || j >= n {
        return;
    }

    let im = select(0u, i - 1u, i > 0u);
    let ip = min(i + 1u, n - 1u);
    let jm = select(0u, j - 1u, j > 0u);
    let jp = min(j + 1u, n - 1u);

    let dv_dx = (cell_v(ip, j) - cell_v(im, j)) / (f32(ip - im) * params.dx);
    let du_dy = (cell_u(i, jp) - cell_u(i, jm)) / (f32(jp - jm) * params.dx);
    omega_field[j * n + i] = dv_dx - du_dy;
}

@compute @workgroup_size(16, 16)
fn apply_vorticity_faces(@builtin(global_invocation_id) gid: vec3<u32>) {
    if params.vorticity_eps <= 0.0 {
        return;
    }
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;

    // Face-owned u(i, j): average confinement x-force of cells (i-1, j) and (i, j)
    if i > 0u && i < n && j > 0u && j < n - 1u {
        var fx = 0.0;
        for (var k = 0u; k < 2u; k += 1u) {
            let cx = i - 1u + k;
            if cx > 0u && cx < n - 1u {
                let wl = abs(omega_field[j * n + (cx - 1u)]);
                let wr = abs(omega_field[j * n + (cx + 1u)]);
                let wu = abs(omega_field[(j - 1u) * n + cx]);
                let wd = abs(omega_field[(j + 1u) * n + cx]);
                let g = vec2<f32>(wr - wl, wd - wu);
                let len = length(g);
                if len > 1e-5 {
                    fx += 0.5 * (g.y / len) * omega_field[j * n + cx];
                }
            }
        }
        u_field[j * (n + 1u) + i] += params.vorticity_eps * params.dx * fx * params.dt;
    }

    // Face-owned v(i, j): average confinement y-force of cells (i, j-1) and (i, j)
    if i > 0u && i < n - 1u && j > 0u && j < n {
        var fy = 0.0;
        for (var k = 0u; k < 2u; k += 1u) {
            let cy = j - 1u + k;
            if cy > 0u && cy < n - 1u {
                let wl = abs(omega_field[cy * n + (i - 1u)]);
                let wr = abs(omega_field[cy * n + (i + 1u)]);
                let wu = abs(omega_field[(cy - 1u) * n + i]);
                let wd = abs(omega_field[(cy + 1u) * n + i]);
                let g = vec2<f32>(wr - wl, wd - wu);
                let len = length(g);
                if len > 1e-5 {
                    fy += -0.5 * (g.x / len) * omega_field[cy * n + i];
                }
            }
        }
        v_field[j * n + i] += params.vorticity_eps * params.dx * fy * params.dt;
    }
}

@compute @workgroup_size(16, 16)
fn subtract_mean_p(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }
    p_field[gid.y * n + gid.x] -= stats.mean_p;
}
