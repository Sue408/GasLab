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

struct SimStats {
    max_speed: f32,
    max_pressure: f32,
    mean_p: f32,
    max_vort: f32,
    min_temp: f32,
    max_temp: f32,
    max_smoke: f32,
    probe_valid: f32,
    probe_u: f32,
    probe_v: f32,
    probe_p: f32,
    probe_vort: f32,
    probe_temp: f32,
    probe_aux1: f32,
    probe_aux2: f32,
    probe_solid: f32,
    euler_rho_clamps: f32,
    euler_pressure_clamps: f32,
    euler_velocity_clamps: f32,
    max_velocity: f32,
    pressure_min: f32,
    pressure_max: f32,
};


@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> u_field: array<f32>;
@group(0) @binding(2) var<storage, read_write> v_field: array<f32>;
@group(0) @binding(3) var<storage, read_write> p_field: array<f32>;
@group(0) @binding(4) var<storage, read_write> div_field: array<f32>;
@group(0) @binding(5) var<storage, read_write> omega_field: array<f32>;
@group(0) @binding(6) var<storage, read> stats: SimStats;
@group(0) @binding(7) var<storage, read> solid_fraction: array<f32>;
@group(0) @binding(8) var<uniform> bc: BoundaryUniform;
@group(0) @binding(9) var<storage, read> temp_field: array<vec4<f32>>;

fn edge_val(edge: u32, cell_idx: u32, n: u32) -> f32 {
    let k = min((cell_idx * 64u) / n, 63u);
    let raw = bc.bins[k][edge];
    if raw > 0.0 && (bc.flags & 1u) == 0u {
        return 0.0;
    }
    return raw;
}

fn has_outflow() -> bool {
    return (bc.flags & 1u) != 0u;
}

fn is_solid(i: u32, j: u32) -> bool {
    return solid_fraction[j * params.vel_n + i] >= params.full_solid;
}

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
    if i <= n && j < n {
        let u_idx = j * (n + 1u) + i;
        if i == 0u {
            let bv = edge_val(0u, j, n);
            if is_solid(0u, j) || bv == 0.0 {
                u_field[u_idx] = 0.0;
            } else if bv > 0.0 {
                u_field[u_idx] = bv;
            }
        } else if i == n {
            let bv = edge_val(1u, j, n);
            if is_solid(n - 1u, j) || bv == 0.0 {
                u_field[u_idx] = 0.0;
            } else if bv > 0.0 {
                u_field[u_idx] = -bv;
            }
        } else if is_solid(i - 1u, j) || is_solid(i, j) {
            u_field[u_idx] = 0.0;
        }
    }
    if i < n && j <= n {
        let v_idx = j * n + i;
        if j == 0u {
            let bv = edge_val(2u, i, n);
            if is_solid(i, 0u) || bv == 0.0 {
                v_field[v_idx] = 0.0;
            } else if bv > 0.0 {
                v_field[v_idx] = bv;
            }
        } else if j == n {
            let bv = edge_val(3u, i, n);
            if is_solid(i, n - 1u) || bv == 0.0 {
                v_field[v_idx] = 0.0;
            } else if bv > 0.0 {
                v_field[v_idx] = -bv;
            }
        } else if is_solid(i, j - 1u) || is_solid(i, j) {
            v_field[v_idx] = 0.0;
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
    let idx = j * n + i;
    if is_solid(i, j) {
        div_field[idx] = 0.0;
        return;
    }
    let u_stride = n + 1u;
    let u_l = u_field[j * u_stride + i];
    let u_r = u_field[j * u_stride + i + 1u];
    let v_u = v_field[j * n + i];
    let v_d = v_field[(j + 1u) * n + i];
    let raw_div = ((u_r - u_l) + (v_d - v_u)) / params.dx;
    // Low-Mach thermal expansion: burning cells push surrounding gas outward.
    let burn_rate = max(temp_field[idx].z, 0.0);
    div_field[idx] = raw_div - params.burn_expansion * burn_rate;
}

@compute @workgroup_size(16, 16)
fn subtract_gradient(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;
    let scale = params.dt / params.dx;

    if i <= n && j < n {
        let u_idx = j * (n + 1u) + i;
        if i == 0u {
            let bv = edge_val(0u, j, n);
            if is_solid(0u, j) || bv == 0.0 {
                u_field[u_idx] = 0.0;
            } else if bv > 0.0 {
                u_field[u_idx] = bv;
            } else {
                u_field[u_idx] -= (2.0 * scale) * p_field[j * n];
            }
        } else if i == n {
            let bv = edge_val(1u, j, n);
            if is_solid(n - 1u, j) || bv == 0.0 {
                u_field[u_idx] = 0.0;
            } else if bv > 0.0 {
                u_field[u_idx] = -bv;
            } else {
                u_field[u_idx] += (2.0 * scale) * p_field[j * n + (n - 1u)];
            }
        } else if is_solid(i - 1u, j) || is_solid(i, j) {
            u_field[u_idx] = 0.0;
        } else {
            let p_l = p_field[j * n + (i - 1u)];
            let p_r = p_field[j * n + i];
            u_field[u_idx] -= scale * (p_r - p_l);
        }
    }

    if i < n && j <= n {
        let v_idx = j * n + i;
        if j == 0u {
            let bv = edge_val(2u, i, n);
            if is_solid(i, 0u) || bv == 0.0 {
                v_field[v_idx] = 0.0;
            } else if bv > 0.0 {
                v_field[v_idx] = bv;
            } else {
                v_field[v_idx] -= (2.0 * scale) * p_field[i];
            }
        } else if j == n {
            let bv = edge_val(3u, i, n);
            if is_solid(i, n - 1u) || bv == 0.0 {
                v_field[v_idx] = 0.0;
            } else if bv > 0.0 {
                v_field[v_idx] = -bv;
            } else {
                v_field[v_idx] += (2.0 * scale) * p_field[(n - 1u) * n + i];
            }
        } else if is_solid(i, j - 1u) || is_solid(i, j) {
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
    let idx = j * n + i;
    if is_solid(i, j) {
        omega_field[idx] = 0.0;
        return;
    }

    // Use fluid-side one-sided differences adjacent to solid obstacles so zeroed interior
    // velocities do not manufacture artificial 1-cell shear spikes along walls.
    let raw_im = select(0u, i - 1u, i > 0u);
    let raw_ip = min(i + 1u, n - 1u);
    let raw_jm = select(0u, j - 1u, j > 0u);
    let raw_jp = min(j + 1u, n - 1u);

    let im = select(raw_im, i, is_solid(raw_im, j));
    let ip = select(raw_ip, i, is_solid(raw_ip, j));
    let jm = select(raw_jm, j, is_solid(i, raw_jm));
    let jp = select(raw_jp, j, is_solid(i, raw_jp));

    let dv_dx = select(
        0.0,
        (cell_v(ip, j) - cell_v(im, j)) / (f32(ip - im) * params.dx),
        ip > im,
    );
    let du_dy = select(
        0.0,
        (cell_u(i, jp) - cell_u(i, jm)) / (f32(jp - jm) * params.dx),
        jp > jm,
    );
    omega_field[idx] = dv_dx - du_dy;
}

// Symmetric wall-proximity attenuation for vorticity confinement:
// suppresses artificial curl injection within 1-2 cells of solid obstacles while keeping
// bit-exact mirror symmetry in both X and Y.
fn solid_vort_atten(cx: u32, cy: u32, n: u32) -> f32 {
    let xi = i32(cx);
    let yi = i32(cy);
    let ni = i32(n);
    var near1 = 0.0;
    var near2 = 0.0;
    for (var dy = -2; dy <= 2; dy += 1) {
        let ny = clamp(yi + dy, 0, ni - 1);
        for (var dx = -2; dx <= 2; dx += 1) {
            let nx = clamp(xi + dx, 0, ni - 1);
            let s = solid_fraction[u32(ny) * n + u32(nx)];
            if abs(dx) <= 1 && abs(dy) <= 1 {
                near1 = max(near1, s);
            } else {
                near2 = max(near2, s);
            }
        }
    }
    let f1 = 1.0 - smoothstep(0.05, 0.35, near1);
    let f2 = 1.0 - 0.65 * smoothstep(0.15, 0.70, near2);
    return f1 * f2;
}

// Split into u and v dispatches so neither reads faces being concurrently written by neighbor threads.
@compute @workgroup_size(16, 16)
fn apply_vorticity_u(@builtin(global_invocation_id) gid: vec3<u32>) {
    if params.vorticity_eps <= 0.0 {
        return;
    }
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;

    // Skip the 1-cell border margin and damp near solid obstacles so artificial vorticity
    // confinement never amplifies wall or open-boundary shear into numerical jitter.
    if i > 1u && i + 1u < n && j > 1u && j + 2u < n && !is_solid(i - 1u, j) && !is_solid(i, j) {
        let u_idx = j * (n + 1u) + i;
        let spd = length(vec2<f32>(u_field[u_idx], 0.5 * (cell_v(i - 1u, j) + cell_v(i, j))));
        let wall_w = min(solid_vort_atten(i - 1u, j, n), solid_vort_atten(i, j, n));
        let gate = smoothstep(0.015, 0.12, spd) * wall_w;
        if gate > 0.0 {
            var fx_terms = vec2<f32>(0.0, 0.0);
            for (var k = 0u; k < 2u; k += 1u) {
                let cx = i - 1u + k;
                if cx > 0u && cx < n - 1u {
                    let wl = abs(omega_field[j * n + (cx - 1u)]);
                    let wr = abs(omega_field[j * n + (cx + 1u)]);
                    let wu = abs(omega_field[(j - 1u) * n + cx]);
                    let wd = abs(omega_field[(j + 1u) * n + cx]);
                    let g = vec2<f32>(wr - wl, wd - wu);
                    let len = length(g);
                    fx_terms[k] = 0.5 * (g.y / (len + 0.5)) * omega_field[j * n + cx];
                }
            }
            let fx = fx_terms.x + fx_terms.y;
            u_field[u_idx] += params.vorticity_eps * gate * params.dx * fx * params.dt;
        }
    }
}

@compute @workgroup_size(16, 16)
fn apply_vorticity_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    if params.vorticity_eps <= 0.0 {
        return;
    }
    let n = params.vel_n;
    let i = gid.x;
    let j = gid.y;

    if i > 1u && i + 2u < n && j > 1u && j + 1u < n && !is_solid(i, j - 1u) && !is_solid(i, j) {
        let v_idx = j * n + i;
        let spd = length(vec2<f32>(0.5 * (cell_u(i, j - 1u) + cell_u(i, j)), v_field[v_idx]));
        let wall_w = min(solid_vort_atten(i, j - 1u, n), solid_vort_atten(i, j, n));
        let gate = smoothstep(0.015, 0.12, spd) * wall_w;
        if gate > 0.0 {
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
                    fy += -0.5 * (g.x / (len + 0.5)) * omega_field[cy * n + i];
                }
            }
            v_field[v_idx] += params.vorticity_eps * gate * params.dx * fy * params.dt;
        }
    }
}

@compute @workgroup_size(16, 16)
fn subtract_mean_p(@builtin(global_invocation_id) gid: vec3<u32>) {
    if has_outflow() {
        return;
    }
    let n = params.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }
    let idx = gid.y * n + gid.x;
    if is_solid(gid.x, gid.y) {
        p_field[idx] = 0.0;
    } else {
        p_field[idx] -= stats.mean_p;
    }
}
