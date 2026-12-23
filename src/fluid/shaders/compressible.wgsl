// Prepended at runtime with SOLID_SDF_WGSL (ShapeGpu, SolidUniform, shape_sdf).
// 2D Ideal-Gas Compressible Euler Solver: MUSCL (Van Leer) + HLLC Riemann flux + SSP-RK2.
// Conserved state per cell: U = (rho, rho*u, rho*v, E), gamma = 1.4, ambient c0 = 1.0.

struct EulerParams {
    vel_n: u32,
    dt_sub: f32,
    dx: f32,
    stage: u32, // 0 = RK2 predictor (U1 = U0 + dt*L(U0)), 1 = RK2 corrector (Un+1 = 0.5*(U0 + U1 + dt*L(U1)))
};

struct BoundaryUniform {
    flags: u32, hover_meta: u32, selected_meta: u32, _pad: u32,
    overlay_ranges: vec4<f32>,
    bins: array<vec4<f32>, 64>,
};

struct SourceUniform {
    pos_uv: vec2<f32>,
    prev_uv: vec2<f32>,
    delta_uv: vec2<f32>,
    radius_uv: f32,
    strength: f32,
    color_oklab: vec3<f32>,
    mode: u32, // 0=none, 1=tracer_add, 2=tracer_erase, 3=stir, 4=heat, 5=cool, 6=vel_damp, 7=fuel_add, 8=ignite
    dt: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct EmitterGpu { pos_dir: vec4<f32>, color_rate: vec4<f32>, geom_heat: vec4<f32> };
struct EmitterUniform { vel_n: u32, tracer_n: u32, dt: f32, count: u32, emitters: array<EmitterGpu, 32> };

const GAMMA: f32 = 1.4;
const GM1: f32 = 0.4;
const RHO_AMB: f32 = 1.0;
const P_AMB: f32 = 1.0 / 1.4;
const E_AMB: f32 = 1.0 / (1.4 * 0.4);
const RHO_MIN: f32 = 0.03;
const RHO_MAX: f32 = 12.0;
const P_MIN: f32 = 0.015;
const P_MAX: f32 = 25.0;

fn cons_to_prim(u: vec4<f32>) -> vec4<f32> {
    let rho = clamp(u.x, RHO_MIN, RHO_MAX);
    let inv_r = 1.0 / rho;
    let vx = clamp(u.y * inv_r, -8.0, 8.0);
    let vy = clamp(u.z * inv_r, -8.0, 8.0);
    let p = clamp(GM1 * (u.w - 0.5 * rho * (vx * vx + vy * vy)), P_MIN, P_MAX);
    return vec4<f32>(rho, vx, vy, p);
}

fn prim_to_cons(w: vec4<f32>) -> vec4<f32> {
    let rho = clamp(w.x, RHO_MIN, RHO_MAX);
    let vx = clamp(w.y, -8.0, 8.0);
    let vy = clamp(w.z, -8.0, 8.0);
    let p = clamp(w.w, P_MIN, P_MAX);
    let e = p / GM1 + 0.5 * rho * (vx * vx + vy * vy);
    return vec4<f32>(rho, rho * vx, rho * vy, e);
}

fn sound_speed(w: vec4<f32>) -> f32 {
    return sqrt(GAMMA * max(w.w, P_MIN) / max(w.x, RHO_MIN));
}

fn van_leer(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let prod = a * b;
    let denom = a + b;
    let safe_d = select(vec4<f32>(1.0), denom, abs(denom) > vec4<f32>(1e-8));
    return select(vec4<f32>(0.0), (2.0 * prod) / safe_d, prod > vec4<f32>(0.0));
}

// Rotational-invariant HLLC Riemann flux in normal/tangent frame: w = (rho, un, ut, p).
fn hllc_flux_1d(wl: vec4<f32>, wr: vec4<f32>) -> vec4<f32> {
    let rl = wl.x; let unl = wl.y; let utl = wl.z; let pl = wl.w;
    let rr = wr.x; let unr = wr.y; let utr = wr.z; let pr = wr.w;

    let al = sqrt(GAMMA * pl / rl);
    let ar = sqrt(GAMMA * pr / rr);
    let sl = min(unl - al, unr - ar);
    let sr = max(unl + al, unr + ar);

    let el = pl / GM1 + 0.5 * rl * (unl * unl + utl * utl);
    let er = pr / GM1 + 0.5 * rr * (unr * unr + utr * utr);
    let ul = vec4<f32>(rl, rl * unl, rl * utl, el);
    let ur = vec4<f32>(rr, rr * unr, rr * utr, er);

    let fl = vec4<f32>(rl * unl, rl * unl * unl + pl, rl * unl * utl, (el + pl) * unl);
    let fr = vec4<f32>(rr * unr, rr * unr * unr + pr, rr * unr * utr, (er + pr) * unr);

    if sl >= 0.0 {
        return fl;
    }
    if sr <= 0.0 {
        return fr;
    }

    let d_l = rl * (sl - unl);
    let d_r = rr * (sr - unr);
    let denom = d_l - d_r;
    let s_star = select(
        0.5 * (unl + unr),
        (pr - pl + d_l * unl - d_r * unr) / denom,
        abs(denom) > 1e-7,
    );

    if s_star >= 0.0 {
        let fac = rl * (sl - unl) / select(1e-7, sl - s_star, abs(sl - s_star) > 1e-7);
        let e_star = el / rl + (s_star - unl) * (s_star + pl / select(-1e-7, rl * (sl - unl), abs(rl * (sl - unl)) > 1e-7));
        let u_star = vec4<f32>(fac, fac * s_star, fac * utl, fac * e_star);
        return fl + sl * (u_star - ul);
    }
    let fac = rr * (sr - unr) / select(-1e-7, sr - s_star, abs(sr - s_star) > 1e-7);
    let e_star = er / rr + (s_star - unr) * (s_star + pr / select(1e-7, rr * (sr - unr), abs(rr * (sr - unr)) > 1e-7));
    let u_star = vec4<f32>(fac, fac * s_star, fac * utr, fac * e_star);
    return fr + sr * (u_star - ur);
}

fn hllc_flux_x(wl: vec4<f32>, wr: vec4<f32>) -> vec4<f32> {
    return hllc_flux_1d(wl, wr);
}

fn hllc_flux_y(wl: vec4<f32>, wr: vec4<f32>) -> vec4<f32> {
    let f = hllc_flux_1d(vec4<f32>(wl.x, wl.z, wl.y, wl.w), vec4<f32>(wr.x, wr.z, wr.y, wr.w));
    return vec4<f32>(f.x, f.z, f.y, f.w);
}

// --- RK2 stage pass bindings ---
@group(0) @binding(0) var<uniform> ep: EulerParams;
@group(0) @binding(1) var<storage, read> u_orig: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> u_src: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> u_dst: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> solid_frac: array<f32>;
@group(0) @binding(5) var<uniform> bc: BoundaryUniform;
@group(0) @binding(6) var<uniform> solid: SolidUniform;

fn is_solid_cell(i: i32, j: i32, n: i32) -> bool {
    if i < 0 || i >= n || j < 0 || j >= n {
        return false;
    }
    return solid_frac[u32(j) * u32(n) + u32(i)] >= FULL_SOLID;
}

fn moving_solid_vel(p: vec2<f32>) -> vec2<f32> {
    if solid.moving_flag == 0u {
        return vec2<f32>(0.0);
    }
    let count = min(solid.shape_count, 64u);
    var best_d = 3.0 * ep.dx;
    var best_v = vec2<f32>(0.0);
    for (var k = 0u; k < count; k += 1u) {
        let s = solid.shapes[k];
        if dot(s.xform.zw, s.xform.zw) < 1e-6 {
            continue;
        }
        let d = abs(shape_sdf(p, s));
        if d < best_d {
            best_d = d;
            best_v = s.xform.zw;
        }
    }
    return best_v;
}

fn edge_bc_val(edge: u32, cell_idx: u32, n: u32) -> f32 {
    let k = min((cell_idx * 64u) / n, 63u);
    let raw = bc.bins[k][edge];
    if raw > 0.0 && (bc.flags & 1u) == 0u {
        return 0.0;
    }
    return raw;
}

// Build ghost primitive state for outer domain edge (outward_dir = -1 for left/top, +1 for right/bottom).
fn boundary_ghost(w_in: vec4<f32>, bv: f32, is_x: bool, outward: f32) -> vec4<f32> {
    let un = select(w_in.z, w_in.y, is_x);
    let ut = select(w_in.y, w_in.z, is_x);
    var gn = -un;
    var gt = ut;
    var gr = w_in.x;
    var gp = w_in.w;

    if bv < 0.0 {
        // Non-reflecting outflow: supersonic extrapolates fully; subsonic relaxes pressure to P_AMB.
        let c = sound_speed(w_in);
        let u_out = un * outward;
        if u_out >= c {
            gn = un;
        } else {
            gp = P_AMB;
            gr = clamp(w_in.x * pow(P_AMB / max(w_in.w, P_MIN), 1.0 / GAMMA), RHO_MIN, RHO_MAX);
            gn = select(un * 0.65, un, u_out > 0.0);
        }
    } else if bv > 0.0 {
        // Explicit inflow mode encoded by BoundaryConfig::to_uniform:
        // bv >= MACH_BIN_OFFSET -> Mach freestream (raw Mach = bv - 10);
        // bv <  MACH_BIN_OFFSET -> plenum total-pressure parameter p0/p_amb = 1 + 3.2*param^2.
        let inward = -outward;
        let is_mach = bv >= 10.0;
        let param = select(bv, bv - 10.0, is_mach);
        if is_mach {
            gr = RHO_AMB;
            gp = P_AMB;
            gn = inward * param;
            gt = 0.0;
        } else {
            let p0 = P_AMB * (1.0 + 3.2 * param * param);
            let p_eff = clamp(w_in.w, p0 * 0.5283, p0);
            let pr_ratio = max(p0 / p_eff, 1.0);
            let m2 = max((pow(pr_ratio, GM1 / GAMMA) - 1.0) * (2.0 / GM1), 0.0);
            let t_rel = 1.0 / (1.0 + 0.5 * GM1 * m2);
            let rho_in = clamp((p_eff / P_AMB) / max(t_rel, 0.25), RHO_MIN, RHO_MAX);
            let a_in = sqrt(GAMMA * p_eff / rho_in);
            gr = rho_in;
            gp = p_eff;
            gn = inward * sqrt(m2) * a_in;
            gt = 0.0;
        }
    }

    return select(vec4<f32>(gr, gt, gn, gp), vec4<f32>(gr, gn, gt, gp), is_x);
}

fn solid_ghost(w_in: vec4<f32>, p_face: vec2<f32>, is_x: bool) -> vec4<f32> {
    let vs = moving_solid_vel(p_face);
    if is_x {
        return vec4<f32>(w_in.x, 2.0 * vs.x - w_in.y, w_in.z, w_in.w);
    }
    return vec4<f32>(w_in.x, w_in.y, 2.0 * vs.y - w_in.z, w_in.w);
}

fn fetch_prim(i: i32, j: i32, n: i32, ref_w: vec4<f32>, is_x: bool) -> vec4<f32> {
    let nu = u32(n);
    if i < 0 {
        return boundary_ghost(ref_w, edge_bc_val(0u, u32(clamp(j, 0, n - 1)), nu), true, -1.0);
    }
    if i >= n {
        return boundary_ghost(ref_w, edge_bc_val(1u, u32(clamp(j, 0, n - 1)), nu), true, 1.0);
    }
    if j < 0 {
        return boundary_ghost(ref_w, edge_bc_val(2u, u32(clamp(i, 0, n - 1)), nu), false, -1.0);
    }
    if j >= n {
        return boundary_ghost(ref_w, edge_bc_val(3u, u32(clamp(i, 0, n - 1)), nu), false, 1.0);
    }
    if is_solid_cell(i, j, n) {
        let p = vec2<f32>((f32(i) + 0.5) * ep.dx, (f32(j) + 0.5) * ep.dx);
        return solid_ghost(ref_w, p, is_x);
    }
    return cons_to_prim(u_src[u32(j) * nu + u32(i)]);
}

fn slope_x(i: i32, j: i32, n: i32, w: vec4<f32>) -> vec4<f32> {
    if i <= 0 || i >= n - 1 || is_solid_cell(i - 1, j, n) || is_solid_cell(i + 1, j, n) {
        return vec4<f32>(0.0);
    }
    let wl = cons_to_prim(u_src[u32(j) * u32(n) + u32(i - 1)]);
    let wr = cons_to_prim(u_src[u32(j) * u32(n) + u32(i + 1)]);
    return van_leer(w - wl, wr - w);
}

fn slope_y(i: i32, j: i32, n: i32, w: vec4<f32>) -> vec4<f32> {
    if j <= 0 || j >= n - 1 || is_solid_cell(i, j - 1, n) || is_solid_cell(i, j + 1, n) {
        return vec4<f32>(0.0);
    }
    let wu = cons_to_prim(u_src[u32(j - 1) * u32(n) + u32(i)]);
    let wd = cons_to_prim(u_src[u32(j + 1) * u32(n) + u32(i)]);
    return van_leer(w - wu, wd - w);
}

fn safe_prim(w: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(clamp(w.x, RHO_MIN, RHO_MAX), clamp(w.y, -8.0, 8.0), clamp(w.z, -8.0, 8.0), clamp(w.w, P_MIN, P_MAX));
}

@compute @workgroup_size(16, 16)
fn euler_rk2_stage(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(ep.vel_n);
    let i = i32(gid.x);
    let j = i32(gid.y);
    if i >= n || j >= n {
        return;
    }
    let idx = gid.y * ep.vel_n + gid.x;
    if is_solid_cell(i, j, n) {
        u_dst[idx] = vec4<f32>(RHO_AMB, 0.0, 0.0, E_AMB);
        return;
    }

    let u_c = u_src[idx];
    let w_c = cons_to_prim(u_c);
    let sx_c = slope_x(i, j, n, w_c);
    let sy_c = slope_y(i, j, n, w_c);

    // X fluxes: left face (i - 1/2) and right face (i + 1/2)
    let w_l = fetch_prim(i - 1, j, n, w_c, true);
    let w_r = fetch_prim(i + 1, j, n, w_c, true);
    let sx_l = select(vec4<f32>(0.0), slope_x(i - 1, j, n, w_l), i > 0 && !is_solid_cell(i - 1, j, n));
    let sx_r = select(vec4<f32>(0.0), slope_x(i + 1, j, n, w_r), i + 1 < n && !is_solid_cell(i + 1, j, n));

    let f_left = hllc_flux_x(safe_prim(w_l + 0.5 * sx_l), safe_prim(w_c - 0.5 * sx_c));
    let f_right = hllc_flux_x(safe_prim(w_c + 0.5 * sx_c), safe_prim(w_r - 0.5 * sx_r));

    // Y fluxes: top face (j - 1/2) and bottom face (j + 1/2)
    let w_u = fetch_prim(i, j - 1, n, w_c, false);
    let w_d = fetch_prim(i, j + 1, n, w_c, false);
    let sy_u = select(vec4<f32>(0.0), slope_y(i, j - 1, n, w_u), j > 0 && !is_solid_cell(i, j - 1, n));
    let sy_d = select(vec4<f32>(0.0), slope_y(i, j + 1, n, w_d), j + 1 < n && !is_solid_cell(i, j + 1, n));

    let g_up = hllc_flux_y(safe_prim(w_u + 0.5 * sy_u), safe_prim(w_c - 0.5 * sy_c));
    let g_down = hllc_flux_y(safe_prim(w_c + 0.5 * sy_c), safe_prim(w_d - 0.5 * sy_d));

    let inv_dx = 1.0 / ep.dx;
    let rhs = -((f_right - f_left) + (g_down - g_up)) * inv_dx;
    let u_euler = u_c + ep.dt_sub * rhs;
    let u_next = select(u_euler, 0.5 * (u_orig[idx] + u_euler), ep.stage != 0u);
    u_dst[idx] = u_next;
}

// --- Reset ambient state ---
@group(0) @binding(1) var<storage, read_write> u_rw: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn euler_reset_ambient(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = ep.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }
    u_rw[gid.y * n + gid.x] = vec4<f32>(RHO_AMB, 0.0, 0.0, E_AMB);
}

// --- Interactive mouse sources & persistent emitters in compressible mode ---
@group(0) @binding(2) var<storage, read> solid_src_f: array<f32>;
@group(0) @binding(3) var<uniform> src_u: SourceUniform;

@compute @workgroup_size(16, 16)
fn euler_apply_sources(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = ep.vel_n;
    if gid.x >= n || gid.y >= n || src_u.mode < 3u || src_u.mode > 6u {
        return;
    }
    let idx = gid.y * n + gid.x;
    if solid_src_f[idx] >= FULL_SOLID {
        return;
    }
    let p = vec2<f32>((f32(gid.x) + 0.5) * ep.dx, (f32(gid.y) + 0.5) * ep.dx);
    let ab = src_u.pos_uv - src_u.prev_uv;
    let ab2 = dot(ab, ab);
    let t = select(0.0, clamp(dot(p - src_u.prev_uv, ab) / ab2, 0.0, 1.0), ab2 > 1e-8);
    let d = length(p - (src_u.prev_uv + ab * t));
    let r = max(src_u.radius_uv, ep.dx);
    if d >= r * 2.5 {
        return;
    }
    let w_g = exp(-d * d / (r * r * 0.45));
    var w = cons_to_prim(u_rw[idx]);
    if src_u.mode == 3u {
        let dv = clamp(src_u.delta_uv * (src_u.strength * 26.0 * w_g), vec2<f32>(-2.5), vec2<f32>(2.5));
        w.y = clamp(w.y + dv.x, -5.0, 5.0);
        w.z = clamp(w.z + dv.y, -5.0, 5.0);
    } else if src_u.mode == 6u {
        let damp = exp(-src_u.strength * 14.0 * w_g * src_u.dt);
        w.y *= damp;
        w.z *= damp;
    } else if src_u.mode == 4u {
        // LMB Heat/Blast: inject high pressure & energy -> launches sharp blast shockwave!
        let dp = src_u.strength * 18.0 * w_g * src_u.dt;
        w.w = clamp(w.w + dp, P_MIN, P_MAX);
        w.x = clamp(w.x + dp * 0.35, RHO_MIN, RHO_MAX);
    } else if src_u.mode == 5u {
        // RMB Cool/Rarefaction: local pressure drop -> expansion wave
        let factor = exp(-src_u.strength * 8.0 * w_g * src_u.dt);
        w.w = max(w.w * factor, P_MIN * 2.0);
        w.x = max(w.x * (0.5 + 0.5 * factor), RHO_MIN * 2.0);
    }
    u_rw[idx] = prim_to_cons(w);
}

@group(0) @binding(3) var<uniform> em_u: EmitterUniform;

@compute @workgroup_size(16, 16)
fn euler_apply_emitters(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = ep.vel_n;
    let count = min(em_u.count, 32u);
    if count == 0u || gid.x >= n || gid.y >= n {
        return;
    }
    let idx = gid.y * n + gid.x;
    if solid_src_f[idx] >= FULL_SOLID {
        return;
    }
    let p = vec2<f32>((f32(gid.x) + 0.5) * ep.dx, (f32(gid.y) + 0.5) * ep.dx);
    var w = cons_to_prim(u_rw[idx]);
    var touched = false;
    for (var k = 0u; k < count; k += 1u) {
        let e = em_u.emitters[k];
        if e.geom_heat.w < 0.5 {
            continue;
        }
        let jpwr = length(e.pos_dir.zw);
        let heat = e.geom_heat.z;
        if jpwr < 1e-4 && abs(heat) < 1e-4 {
            continue;
        }
        let r = max(e.geom_heat.x, ep.dx);
        let d = length(p - e.pos_dir.xy);
        if d >= r * 2.5 {
            continue;
        }
        let wg = exp(-d * d / (r * r * 0.45));
        let alpha = 1.0 - exp(-22.0 * wg * em_u.dt);
        if jpwr >= 1e-4 {
            let tv = e.pos_dir.zw * 1.45;
            w.y = mix(w.y, tv.x, alpha);
            w.z = mix(w.z, tv.y, alpha);
            w.w = mix(w.w, P_AMB * (1.0 + 0.8 * jpwr), alpha * 0.6);
            touched = true;
        }
        if abs(heat) >= 1e-4 {
            let tp = clamp(P_AMB * (1.0 + heat * 1.6), P_MIN * 2.0, P_MAX);
            w.w = mix(w.w, tp, alpha);
            touched = true;
        }
    }
    if touched {
        u_rw[idx] = prim_to_cons(w);
    }
}

// --- Sync conserved Euler state to shared display/tracer/stats buffers (zero extra display bindings!) ---
@group(0) @binding(1) var<storage, read> u_sync: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> solid_sync: array<f32>;
@group(0) @binding(3) var<storage, read_write> u_mac: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_mac: array<f32>;
@group(0) @binding(5) var<storage, read_write> p_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> temp_out: array<vec4<f32>>;

fn face_avg_vel(idx_a: u32, idx_b: u32, is_x: bool) -> f32 {
    if solid_sync[idx_a] >= FULL_SOLID || solid_sync[idx_b] >= FULL_SOLID {
        return 0.0;
    }
    let wa = cons_to_prim(u_sync[idx_a]);
    let wb = cons_to_prim(u_sync[idx_b]);
    return 0.5 * select(wa.z + wb.z, wa.y + wb.y, is_x);
}

@compute @workgroup_size(16, 16)
fn euler_sync_fields(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = ep.vel_n;
    let i = gid.x;
    let j = gid.y;

    if i < n && j < n {
        let idx = j * n + i;
        if solid_sync[idx] >= FULL_SOLID {
            p_out[idx] = 0.0;
            temp_out[idx] = vec4<f32>(0.0);
        } else {
            let w = cons_to_prim(u_sync[idx]);
            let mach = length(w.yz) / max(sound_speed(w), 1e-4);
            let t_rel = clamp(w.w / (w.x * P_AMB) - 1.0, -0.99, 8.0);
            p_out[idx] = w.w - P_AMB;
            temp_out[idx] = vec4<f32>(t_rel, w.x - RHO_AMB, mach, 0.0);
        }
    }
    if i <= n && j < n {
        let a = j * n + select(i - 1u, 0u, i == 0u);
        let b = j * n + min(i, n - 1u);
        u_mac[j * (n + 1u) + i] = face_avg_vel(a, b, true);
    }
    if i < n && j <= n {
        let a = select(j - 1u, 0u, j == 0u) * n + i;
        let b = min(j, n - 1u) * n + i;
        v_mac[j * n + i] = face_avg_vel(a, b, false);
    }
}
