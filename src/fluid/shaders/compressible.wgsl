// Prepended at runtime with SOLID_SDF_WGSL (ShapeGpu, SolidUniform, shape_sdf).
// 2D Ideal-Gas Reactive Compressible Euler Solver:
//   MUSCL (Van Leer) + HLLC Riemann flux + Contact-Upwind Species Transport + SSP-RK2 + Exothermic Chemistry.
// Conserved state per cell:
//   U  = (rho, rho*u, rho*v, E), gamma = 1.4, ambient c0 = 1.0, P_AMB = 1/1.4, T_amb = 293 K.
//   Sp = (rho*Y_fuel, burn_rate), where Y_fuel in [0, 1] is premixed stoichiometric fuel mass fraction.

struct EulerParams {
    vel_n: u32,
    dt_sub: f32,
    dx: f32,
    stage: u32, // 0 = RK2 predictor, 1 = RK2 corrector + chemistry / far-field sponge
    pad: u32,
    total_n: u32,
    _pad0: u32,
    _pad1: u32,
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

struct EmitterGpu {
    pos_dir: vec4<f32>,
    color_rate: vec4<f32>,
    geom_heat: vec4<f32>,
    mod_ctrl: vec4<f32>,
    mod_extra: vec4<f32>,  // one_shot_start_sim_time, reserved x3
};
struct EmitterUniform {
    vel_n: u32,
    tracer_n: u32,
    dt: f32,
    count: u32,
    sim_time: f32,
    one_shot_window: f32,
    _pad1: u32,
    _pad2: u32,
    emitters: array<EmitterGpu, 32>,
};

// __EULER_BOUNDS__
// __EMITTER_MOD_CONSTS__

// Reactive Euler thermochemistry (Q_CHEM injected from fluid::bounds):
//   Q_CHEM = 7.2 -> Chapman-Jouguet detonation Ma_CJ ≈ 3.9, self-sustaining even in 2D unconfined clouds.
//   T_IGN_REL = 1.48 -> ~434 K auto-ignition (safely above ambient & oblique wedge shocks, triggered by spark or Ma > 2 shock).
const T_IGN_REL: f32 = 1.48;
const K_RXN: f32 = 260.0;

// State clamps are explicit, counted and surfaced through SimStats: [rho, p/T, vel].
@group(0) @binding(10) var<storage, read_write> clamp_counts: array<atomic<u32>>;

const CLAMP_RHO: u32 = 1u;
const CLAMP_PRESSURE: u32 = 2u;
const CLAMP_VELOCITY: u32 = 4u;

// Roundoff tolerance: exact-bound states must not re-trigger clamp counters every stage.
const RHO_TOL: f32 = 1e-5;
const P_TOL: f32 = 1e-4;
const VEL_TOL: f32 = 1e-4;

fn clean_finite(v: f32, fallback: f32) -> f32 {
    return select(fallback, v, v == v && abs(v) < 1e20);
}

fn all_finite4(v: vec4<f32>) -> bool {
    return v.x == v.x && v.y == v.y && v.z == v.z && v.w == v.w
        && abs(v.x) < 1e20 && abs(v.y) < 1e20 && abs(v.z) < 1e20 && abs(v.w) < 1e20;
}

fn max_pressure_at(rho: f32) -> f32 {
    return min(P_MAX, rho * P_AMB * THETA_MAX);
}

fn safe_prim(w: vec4<f32>) -> vec4<f32> {
    let rho = clamp(clean_finite(w.x, RHO_AMB), RHO_MIN, RHO_MAX);
    let vx = clamp(clean_finite(w.y, 0.0), -VEL_MAX, VEL_MAX);
    let vy = clamp(clean_finite(w.z, 0.0), -VEL_MAX, VEL_MAX);
    let p = clamp(clean_finite(w.w, P_AMB), P_MIN, max_pressure_at(rho));
    return vec4<f32>(rho, vx, vy, p);
}

fn cons_to_prim(u: vec4<f32>) -> vec4<f32> {
    let rho = clamp(clean_finite(u.x, RHO_AMB), RHO_MIN, RHO_MAX);
    let inv_r = 1.0 / rho;
    let vx = clamp(clean_finite(u.y * inv_r, 0.0), -VEL_MAX, VEL_MAX);
    let vy = clamp(clean_finite(u.z * inv_r, 0.0), -VEL_MAX, VEL_MAX);
    let p = GM1 * (clean_finite(u.w, E_AMB) - 0.5 * rho * (vx * vx + vy * vy));
    return safe_prim(vec4<f32>(rho, vx, vy, p));
}

fn prim_to_cons(w: vec4<f32>) -> vec4<f32> {
    let q = safe_prim(w);
    let e = q.w / GM1 + 0.5 * q.x * (q.y * q.y + q.z * q.z);
    return vec4<f32>(q.x, q.x * q.y, q.x * q.z, e);
}

fn sound_speed(w: vec4<f32>) -> f32 {
    let rho = clamp(w.x, RHO_MIN, RHO_MAX);
    let p = clamp(w.w, P_MIN, max_pressure_at(rho));
    return sqrt(GAMMA * p / rho);
}

fn count_clamp_mask(mask: u32) {
    if (mask & CLAMP_RHO) != 0u {
        atomicAdd(&clamp_counts[0], 1u);
    }
    if (mask & CLAMP_PRESSURE) != 0u {
        atomicAdd(&clamp_counts[1], 1u);
    }
    if (mask & CLAMP_VELOCITY) != 0u {
        atomicAdd(&clamp_counts[2], 1u);
    }
}

fn rho_out_of_bounds(rho: f32) -> bool {
    return rho < RHO_MIN - RHO_TOL || rho > RHO_MAX + RHO_TOL;
}

fn velocity_out_of_bounds(vx: f32, vy: f32) -> bool {
    return abs(vx) > VEL_MAX + VEL_TOL || abs(vy) > VEL_MAX + VEL_TOL;
}

fn pressure_out_of_bounds(p: f32, rho_safe: f32) -> bool {
    return p < P_MIN - P_TOL || p > max_pressure_at(rho_safe) + P_TOL;
}

fn prim_state_mask(w: vec4<f32>) -> u32 {
    if !all_finite4(w) {
        return 7u;
    }
    var mask = 0u;
    if rho_out_of_bounds(w.x) {
        mask |= CLAMP_RHO;
    }
    let rho_safe = clamp(w.x, RHO_MIN, RHO_MAX);
    if velocity_out_of_bounds(w.y, w.z) {
        mask |= CLAMP_VELOCITY;
    }
    if pressure_out_of_bounds(w.w, rho_safe) {
        mask |= CLAMP_PRESSURE;
    }
    return mask;
}

fn raw_state_mask(u: vec4<f32>) -> u32 {
    if !all_finite4(u) {
        return 7u;
    }
    var mask = 0u;
    if rho_out_of_bounds(u.x) {
        mask |= CLAMP_RHO;
    }
    let rho_safe = clamp(u.x, RHO_MIN, RHO_MAX);
    let inv_r = 1.0 / rho_safe;
    let vx = u.y * inv_r;
    let vy = u.z * inv_r;
    if vx != vx || vy != vy || abs(vx) > 1e20 || abs(vy) > 1e20 {
        return 7u;
    }
    if velocity_out_of_bounds(vx, vy) {
        mask |= CLAMP_VELOCITY;
    }
    // Match cons_to_prim repair order: velocity is clamped before pressure is evaluated.
    let vx_c = clamp(vx, -VEL_MAX, VEL_MAX);
    let vy_c = clamp(vy, -VEL_MAX, VEL_MAX);
    let p = GM1 * (u.w - 0.5 * rho_safe * (vx_c * vx_c + vy_c * vy_c));
    if p != p || abs(p) > 1e20 || pressure_out_of_bounds(p, rho_safe) {
        mask |= CLAMP_PRESSURE;
    }
    return mask;
}

fn enforce_conserved_bounds(u: vec4<f32>) -> vec4<f32> {
    let mask = raw_state_mask(u);
    if mask == 0u {
        return u;
    }
    count_clamp_mask(mask);
    return prim_to_cons(cons_to_prim(u));
}

fn enforce_prim_bounds(w: vec4<f32>) -> vec4<f32> {
    let mask = prim_state_mask(w);
    if mask == 0u {
        return w;
    }
    count_clamp_mask(mask);
    return safe_prim(w);
}

fn van_leer(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let prod = a * b;
    let denom = a + b;
    let safe_d = select(vec4<f32>(1.0), denom, abs(denom) > vec4<f32>(1e-8));
    return select(vec4<f32>(0.0), (2.0 * prod) / safe_d, prod > vec4<f32>(0.0));
}

fn van_leer_f(a: f32, b: f32) -> f32 {
    let prod = a * b;
    let denom = a + b;
    let safe_d = select(1.0, denom, abs(denom) > 1e-8);
    return select(0.0, (2.0 * prod) / safe_d, prod > 0.0);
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

// --- RK2 stage pass bindings (7 storage buffers <= WebGPU 8-buffer limit) ---
@group(0) @binding(0) var<uniform> ep: EulerParams;
@group(0) @binding(1) var<storage, read> u_orig: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> u_src: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> u_dst: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> solid_frac: array<f32>;
@group(0) @binding(5) var<uniform> bc: BoundaryUniform;
@group(0) @binding(6) var<uniform> solid: SolidUniform;
@group(0) @binding(7) var<storage, read> sp_orig: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read> sp_src: array<vec2<f32>>;
@group(0) @binding(9) var<storage, read_write> sp_dst: array<vec2<f32>>;

fn gidx(i: i32, j: i32) -> u32 {
    return u32(j + i32(ep.pad)) * ep.total_n + u32(i + i32(ep.pad));
}

fn is_solid_cell(i: i32, j: i32, n: i32) -> bool {
    if i < 0 || i >= n || j < 0 || j >= n {
        return false;
    }
    return solid_frac[u32(j) * u32(n) + u32(i)] >= FULL_SOLID;
}

// 1D normalized depth into the hidden far-field sponge (0 inside [0, n), (0..1] in the pad).
fn pad_depth_1d(idx: i32, n: i32, pad: i32) -> f32 {
    if idx < 0 {
        return f32(-idx) / f32(pad);
    }
    if idx >= n {
        return f32(idx - n + 1) / f32(pad);
    }
    return 0.0;
}

fn pad_depth(i: i32, j: i32, n: i32, pad: i32) -> f32 {
    let sx = pad_depth_1d(i, n, pad);
    let sy = pad_depth_1d(j, n, pad);
    return clamp(length(vec2<f32>(sx, sy)), 0.0, 1.0);
}

// Smooth quadratic cell-width stretch factor: 1.0 inside visible domain, rising smoothly
// (~1.4% first step -> 15x at outer rim) so 32 hidden cells span ~0.7 domain widths with
// zero CFL penalty and negligible metric reflection.
fn cell_scale_1d(idx: i32, n: i32, pad: i32) -> f32 {
    let s = pad_depth_1d(idx, n, pad);
    return 1.0 + 14.0 * s * s;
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
        let v_lin = s.xform.zw;
        let omega = bitcast<f32>(s.kind_flags.z);
        if dot(v_lin, v_lin) < 1e-6 && abs(omega) < 1e-4 {
            continue;
        }
        let d = abs(shape_sdf(p, s));
        if d < best_d {
            best_d = d;
            let r = p - s.geom.xy;
            best_v = v_lin + vec2<f32>(-omega * r.y, omega * r.x);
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

// True when (i, j) lies inside the visible canvas OR inside an active Outflow sponge pad
// (corners are active only when both adjacent edge ends are Outflow).
fn is_pad_active(i: i32, j: i32, n: i32, pad: i32) -> bool {
    if i < -pad || i >= n + pad || j < -pad || j >= n + pad {
        return false;
    }
    if i >= 0 && i < n && j >= 0 && j < n {
        return true;
    }
    let nu = u32(n);
    let ic = u32(clamp(i, 0, n - 1));
    let jc = u32(clamp(j, 0, n - 1));
    if i < 0 && edge_bc_val(0u, jc, nu) >= 0.0 {
        return false;
    }
    if i >= n && edge_bc_val(1u, jc, nu) >= 0.0 {
        return false;
    }
    if j < 0 && edge_bc_val(2u, ic, nu) >= 0.0 {
        return false;
    }
    if j >= n && edge_bc_val(3u, ic, nu) >= 0.0 {
        return false;
    }
    return true;
}

fn is_active_fluid(i: i32, j: i32, n: i32, pad: i32) -> bool {
    if !is_pad_active(i, j, n, pad) {
        return false;
    }
    if i >= 0 && i < n && j >= 0 && j < n {
        return !is_solid_cell(i, j, n);
    }
    return true;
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
        // Non-reflecting characteristic outflow:
        // Supersonic outflow extrapolates all 4 waves; subsonic outflow uses zero-gradient
        // velocity with a gentle isentropic pressure anchor (sigma = 0.06) so incident shocks
        // exit cleanly while steady back-pressure never drifts; inward backflow is damped to
        // prevent runaway reverse jets at open boundaries.
        let c = sound_speed(w_in);
        let u_out = un * outward;
        if u_out >= c {
            gn = un;
        } else if u_out >= 0.0 {
            let sigma = 0.06;
            gp = mix(w_in.w, P_AMB, sigma);
            let dp = gp - w_in.w;
            gr = w_in.x + dp / max(c * c, 1e-4);
            gn = un;
        } else {
            // Strictly damp inward backflow at an outflow boundary so it can never self-amplify
            // into a supersonic reverse jet.
            gp = mix(w_in.w, P_AMB, 0.25);
            gr = mix(w_in.x, RHO_AMB, 0.25);
            gn = un * 0.20;
            gt = ut * 0.50;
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
            let rho_in = (p_eff / P_AMB) / max(t_rel, 0.25);
            let rho_safe = clamp(rho_in, RHO_MIN, RHO_MAX);
            let a_in = sqrt(GAMMA * p_eff / rho_safe);
            gr = rho_in;
            gp = p_eff;
            gn = inward * sqrt(m2) * a_in;
            gt = 0.0;
        }
    }

    return enforce_prim_bounds(select(
        vec4<f32>(gr, gt, gn, gp),
        vec4<f32>(gr, gn, gt, gp),
        is_x,
    ));
}

fn solid_ghost(w_in: vec4<f32>, p_face: vec2<f32>, is_x: bool) -> vec4<f32> {
    let vs = moving_solid_vel(p_face);
    if is_x {
        return vec4<f32>(w_in.x, 2.0 * vs.x - w_in.y, w_in.z, w_in.w);
    }
    return vec4<f32>(w_in.x, w_in.y, 2.0 * vs.y - w_in.z, w_in.w);
}

fn fetch_prim(i: i32, j: i32, n: i32, pad: i32, ref_w: vec4<f32>, is_x: bool, outward: f32) -> vec4<f32> {
    if is_active_fluid(i, j, n, pad) {
        return cons_to_prim(u_src[gidx(i, j)]);
    }
    if i >= 0 && i < n && j >= 0 && j < n {
        let p = vec2<f32>((f32(i) + 0.5) * ep.dx, (f32(j) + 0.5) * ep.dx);
        return enforce_prim_bounds(solid_ghost(ref_w, p, is_x));
    }
    // Far outer rim of an active sponge pad -> non-reflecting outflow ghost.
    if i < -pad || i >= n + pad || j < -pad || j >= n + pad {
        return boundary_ghost(ref_w, -1.0, is_x, outward);
    }
    // Inactive pad cell: exact Wall / Inflow boundary condition at the visible border
    // (also smoothly extends Left/Right/Top/Bottom Wall or Inflow across adjacent active pads).
    let nu = u32(n);
    var bv = 0.0;
    if is_x {
        if i < 0 {
            bv = edge_bc_val(0u, u32(clamp(j, 0, n - 1)), nu);
        } else if i >= n {
            bv = edge_bc_val(1u, u32(clamp(j, 0, n - 1)), nu);
        }
    } else {
        if j < 0 {
            bv = edge_bc_val(2u, u32(clamp(i, 0, n - 1)), nu);
        } else if j >= n {
            bv = edge_bc_val(3u, u32(clamp(i, 0, n - 1)), nu);
        }
    }
    return boundary_ghost(ref_w, max(bv, 0.0), is_x, outward);
}

fn cell_yf(idx: u32) -> f32 {
    let rho = max(u_src[idx].x, RHO_MIN);
    return clamp(sp_src[idx].x / rho, 0.0, 1.0);
}

fn fetch_yf(i: i32, j: i32, n: i32, pad: i32, ref_y: f32, is_x: bool) -> f32 {
    if is_active_fluid(i, j, n, pad) {
        return cell_yf(gidx(i, j));
    }
    if (i >= 0 && i < n && j >= 0 && j < n) || i < -pad || i >= n + pad || j < -pad || j >= n + pad {
        return ref_y;
    }
    let nu = u32(n);
    var bv = 0.0;
    if is_x {
        if i < 0 {
            bv = edge_bc_val(0u, u32(clamp(j, 0, n - 1)), nu);
        } else if i >= n {
            bv = edge_bc_val(1u, u32(clamp(j, 0, n - 1)), nu);
        }
    } else {
        if j < 0 {
            bv = edge_bc_val(2u, u32(clamp(i, 0, n - 1)), nu);
        } else if j >= n {
            bv = edge_bc_val(3u, u32(clamp(i, 0, n - 1)), nu);
        }
    }
    return select(ref_y, 0.0, bv > 0.0);
}

fn slope_x(i: i32, j: i32, n: i32, pad: i32, w: vec4<f32>) -> vec4<f32> {
    if !is_active_fluid(i - 1, j, n, pad) || !is_active_fluid(i + 1, j, n, pad) {
        return vec4<f32>(0.0);
    }
    let w_ord = 1.0 - smoothstep(0.0, 0.45, pad_depth(i, j, n, pad));
    if w_ord <= 1e-4 {
        return vec4<f32>(0.0);
    }
    let wl = cons_to_prim(u_src[gidx(i - 1, j)]);
    let wr = cons_to_prim(u_src[gidx(i + 1, j)]);
    return van_leer(w - wl, wr - w) * w_ord;
}

fn slope_y(i: i32, j: i32, n: i32, pad: i32, w: vec4<f32>) -> vec4<f32> {
    if !is_active_fluid(i, j - 1, n, pad) || !is_active_fluid(i, j + 1, n, pad) {
        return vec4<f32>(0.0);
    }
    let w_ord = 1.0 - smoothstep(0.0, 0.45, pad_depth(i, j, n, pad));
    if w_ord <= 1e-4 {
        return vec4<f32>(0.0);
    }
    let wu = cons_to_prim(u_src[gidx(i, j - 1)]);
    let wd = cons_to_prim(u_src[gidx(i, j + 1)]);
    return van_leer(w - wu, wd - w) * w_ord;
}

fn slope_yf_x(i: i32, j: i32, n: i32, pad: i32, yc: f32) -> f32 {
    if !is_active_fluid(i - 1, j, n, pad) || !is_active_fluid(i + 1, j, n, pad) {
        return 0.0;
    }
    let w_ord = 1.0 - smoothstep(0.0, 0.45, pad_depth(i, j, n, pad));
    if w_ord <= 1e-4 {
        return 0.0;
    }
    let yl = cell_yf(gidx(i - 1, j));
    let yr = cell_yf(gidx(i + 1, j));
    return van_leer_f(yc - yl, yr - yc) * w_ord;
}

fn slope_yf_y(i: i32, j: i32, n: i32, pad: i32, yc: f32) -> f32 {
    if !is_active_fluid(i, j - 1, n, pad) || !is_active_fluid(i, j + 1, n, pad) {
        return 0.0;
    }
    let w_ord = 1.0 - smoothstep(0.0, 0.45, pad_depth(i, j, n, pad));
    if w_ord <= 1e-4 {
        return 0.0;
    }
    let yu = cell_yf(gidx(i, j - 1));
    let yd = cell_yf(gidx(i, j + 1));
    return van_leer_f(yc - yu, yd - yc) * w_ord;
}

@compute @workgroup_size(16, 16)
fn euler_rk2_stage(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tn = ep.total_n;
    if gid.x >= tn || gid.y >= tn {
        return;
    }
    let n = i32(ep.vel_n);
    let pad = i32(ep.pad);
    let i = i32(gid.x) - pad;
    let j = i32(gid.y) - pad;
    let idx = gid.y * tn + gid.x;
    if !is_active_fluid(i, j, n, pad) {
        u_dst[idx] = vec4<f32>(RHO_AMB, 0.0, 0.0, E_AMB);
        sp_dst[idx] = vec2<f32>(0.0);
        return;
    }

    let u_c = u_src[idx];
    let w_c = cons_to_prim(u_c);
    let sp_c = sp_src[idx];
    let y_c = clamp(sp_c.x / w_c.x, 0.0, 1.0);

    let sx_c = slope_x(i, j, n, pad, w_c);
    let sy_c = slope_y(i, j, n, pad, w_c);
    let syfx_c = slope_yf_x(i, j, n, pad, y_c);
    let syfy_c = slope_yf_y(i, j, n, pad, y_c);

    // X fluxes: left face (i - 1/2) and right face (i + 1/2)
    let w_l = fetch_prim(i - 1, j, n, pad, w_c, true, -1.0);
    let w_r = fetch_prim(i + 1, j, n, pad, w_c, true, 1.0);
    let y_l = fetch_yf(i - 1, j, n, pad, y_c, true);
    let y_r = fetch_yf(i + 1, j, n, pad, y_c, true);
    let valid_l = is_active_fluid(i - 1, j, n, pad);
    let valid_r = is_active_fluid(i + 1, j, n, pad);
    let sx_l = select(vec4<f32>(0.0), slope_x(i - 1, j, n, pad, w_l), valid_l);
    let sx_r = select(vec4<f32>(0.0), slope_x(i + 1, j, n, pad, w_r), valid_r);
    let syfx_l = select(0.0, slope_yf_x(i - 1, j, n, pad, y_l), valid_l);
    let syfx_r = select(0.0, slope_yf_x(i + 1, j, n, pad, y_r), valid_r);

    let f_left = hllc_flux_x(safe_prim(w_l + 0.5 * sx_l), safe_prim(w_c - 0.5 * sx_c));
    let f_right = hllc_flux_x(safe_prim(w_c + 0.5 * sx_c), safe_prim(w_r - 0.5 * sx_r));
    let fy_left = f_left.x * select(clamp(y_c - 0.5 * syfx_c, 0.0, 1.0), clamp(y_l + 0.5 * syfx_l, 0.0, 1.0), f_left.x >= 0.0);
    let fy_right = f_right.x * select(clamp(y_r - 0.5 * syfx_r, 0.0, 1.0), clamp(y_c + 0.5 * syfx_c, 0.0, 1.0), f_right.x >= 0.0);

    // Y fluxes: top face (j - 1/2) and bottom face (j + 1/2)
    let w_u = fetch_prim(i, j - 1, n, pad, w_c, false, -1.0);
    let w_d = fetch_prim(i, j + 1, n, pad, w_c, false, 1.0);
    let y_u = fetch_yf(i, j - 1, n, pad, y_c, false);
    let y_d = fetch_yf(i, j + 1, n, pad, y_c, false);
    let valid_u = is_active_fluid(i, j - 1, n, pad);
    let valid_d = is_active_fluid(i, j + 1, n, pad);
    let sy_u = select(vec4<f32>(0.0), slope_y(i, j - 1, n, pad, w_u), valid_u);
    let sy_d = select(vec4<f32>(0.0), slope_y(i, j + 1, n, pad, w_d), valid_d);
    let syfy_u = select(0.0, slope_yf_y(i, j - 1, n, pad, y_u), valid_u);
    let syfy_d = select(0.0, slope_yf_y(i, j + 1, n, pad, y_d), valid_d);

    let g_up = hllc_flux_y(safe_prim(w_u + 0.5 * sy_u), safe_prim(w_c - 0.5 * sy_c));
    let g_down = hllc_flux_y(safe_prim(w_c + 0.5 * sy_c), safe_prim(w_d - 0.5 * sy_d));
    let gy_up = g_up.x * select(clamp(y_c - 0.5 * syfy_c, 0.0, 1.0), clamp(y_u + 0.5 * syfy_u, 0.0, 1.0), g_up.x >= 0.0);
    let gy_down = g_down.x * select(clamp(y_d - 0.5 * syfy_d, 0.0, 1.0), clamp(y_c + 0.5 * syfy_c, 0.0, 1.0), g_down.x >= 0.0);

    // Strictly conservative finite-volume divergence on stretched Cartesian cells.
    let inv_dx = 1.0 / (ep.dx * cell_scale_1d(i, n, pad));
    let inv_dy = 1.0 / (ep.dx * cell_scale_1d(j, n, pad));
    let rhs = -((f_right - f_left) * inv_dx + (g_down - g_up) * inv_dy);
    let u_euler = u_c + ep.dt_sub * rhs;
    var u_next = select(u_euler, 0.5 * (u_orig[idx] + u_euler), ep.stage != 0u);
    u_next = enforce_conserved_bounds(u_next);

    let rhs_y = -((fy_right - fy_left) * inv_dx + (gy_down - gy_up) * inv_dy);
    let ry_euler = sp_c.x + ep.dt_sub * rhs_y;
    var ry_next = select(ry_euler, 0.5 * (sp_orig[idx].x + ry_euler), ep.stage != 0u);
    ry_next = clamp(ry_next, 0.0, max(u_next.x, RHO_MIN));

    // Operator-split exothermic reaction (visible domain) or far-field sponge absorption (pad)
    var burn_out = sp_c.y;
    if ep.stage != 0u {
        let s_pad = pad_depth(i, j, n, pad);
        if s_pad > 0.0 {
            let sp_decay = exp(-14.0 * s_pad * s_pad * ep.dt_sub);
            ry_next *= sp_decay;
            burn_out = select(0.0, sp_c.y * sp_decay, sp_c.y > 0.02);

            // Cubic acoustic sponge on p & rho (zero value & slope at s = 0 -> zero border jump).
            // Outward jet/co-flow velocities pass unbraked; only inward backflow is damped.
            var w_s = cons_to_prim(u_next);
            let s2 = s_pad * s_pad;
            let s3 = s2 * s_pad;
            let a_pr = 1.0 - exp(-26.0 * s3 * ep.dt_sub);
            w_s.w = mix(w_s.w, P_AMB, a_pr);
            w_s.x = mix(w_s.x, RHO_AMB, a_pr);

            let damp_back = exp(-32.0 * s2 * ep.dt_sub);
            if i < 0 && w_s.y > 0.0 {
                w_s.y *= damp_back;
            } else if i >= n && w_s.y < 0.0 {
                w_s.y *= damp_back;
            }
            if j < 0 && w_s.z > 0.0 {
                w_s.z *= damp_back;
            } else if j >= n && w_s.z < 0.0 {
                w_s.z *= damp_back;
            }
            u_next = prim_to_cons(w_s);
        } else {
            let w_n = cons_to_prim(u_next);
            let theta = w_n.w / max(w_n.x * P_AMB, 1e-6);
            let yf_n = clamp(ry_next / w_n.x, 0.0, 1.0);
            if yf_n > 1e-4 && theta > T_IGN_REL {
                let arrh = smoothstep(T_IGN_REL, T_IGN_REL + 0.55, theta);
                let frac = 1.0 - exp(-K_RXN * arrh * ep.dt_sub);
                let dy = yf_n * frac;
                let d_ry = w_n.x * dy;
                ry_next = max(0.0, ry_next - d_ry);
                u_next.w += d_ry * Q_CHEM;
                let inst_burn = clamp((dy / max(ep.dt_sub, 1e-6)) * 0.025, 0.0, 6.0);
                burn_out = max(inst_burn, sp_c.y * 0.78);
            } else {
                burn_out = select(0.0, sp_c.y * 0.65, sp_c.y > 0.02);
                // Gentle thermal radiation cooling for very hot exhaust (theta > 1.85 / >540 K):
                // keeps fast supersonic Mach-diamond cores bright while preventing stagnant waste
                // heat from cooking the surrounding chamber up to the temperature clamp.
                if theta > 1.85 {
                    let ke = 0.5 * w_n.x * (w_n.y * w_n.y + w_n.z * w_n.z);
                    let e_int = max(u_next.w - ke, P_MIN / GM1);
                    let e_amb_local = (w_n.x * P_AMB) / GM1;
                    let rad_k = 1.1 * smoothstep(1.85, 4.2, theta);
                    let e_cool = mix(e_amb_local, e_int, exp(-rad_k * ep.dt_sub));
                    u_next.w = ke + e_cool;
                }
            }
        }
        u_next = enforce_conserved_bounds(u_next);
    }

    u_dst[idx] = u_next;
    sp_dst[idx] = vec2<f32>(ry_next, burn_out);
}

// --- Reset ambient state / clear species ---
@group(0) @binding(1) var<storage, read_write> u_rw: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> sp_rw: array<vec2<f32>>;

@compute @workgroup_size(16, 16)
fn euler_reset_ambient(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tn = ep.total_n;
    if gid.x >= tn || gid.y >= tn {
        return;
    }
    let idx = gid.y * tn + gid.x;
    u_rw[idx] = vec4<f32>(RHO_AMB, 0.0, 0.0, E_AMB);
    sp_rw[idx] = vec2<f32>(0.0);
}

@compute @workgroup_size(16, 16)
fn euler_clear_species(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tn = ep.total_n;
    if gid.x >= tn || gid.y >= tn {
        return;
    }
    sp_rw[gid.y * tn + gid.x] = vec2<f32>(0.0);
}

// --- Interactive mouse sources & persistent emitters in compressible mode ---
@group(0) @binding(2) var<storage, read> solid_src_f: array<f32>;
@group(0) @binding(3) var<uniform> src_u: SourceUniform;

@compute @workgroup_size(16, 16)
fn euler_apply_sources(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = ep.vel_n;
    if gid.x >= n || gid.y >= n || src_u.mode < 3u || src_u.mode > 8u {
        return;
    }
    let vis_idx = gid.y * n + gid.x;
    if solid_src_f[vis_idx] >= FULL_SOLID {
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
    let idx = (gid.y + ep.pad) * ep.total_n + (gid.x + ep.pad);
    let w_g = exp(-d * d / (r * r * 0.45));
    var w = cons_to_prim(u_rw[idx]);
    var sp = sp_rw[idx];
    let w_before = w;
    let sp_before = sp;
    if src_u.mode == 3u {
        let dv = clamp(src_u.delta_uv * (src_u.strength * 26.0 * w_g), vec2<f32>(-2.5), vec2<f32>(2.5));
        w.y = w.y + dv.x;
        w.z = w.z + dv.y;
    } else if src_u.mode == 6u {
        let damp = exp(-src_u.strength * 14.0 * w_g * src_u.dt);
        w.y *= damp;
        w.z *= damp;
    } else if src_u.mode == 4u {
        // LMB Heat/Blast: resolution-consistent pressure & energy injection -> sharp blast shockwave
        let res_scale = sqrt(f32(n) / 64.0);
        let dp = src_u.strength * 18.0 * res_scale * w_g * src_u.dt;
        w.w = w.w + dp;
        w.x = w.x + dp * 0.35;
    } else if src_u.mode == 5u {
        // RMB Cool/Rarefaction: local pressure drop -> expansion wave
        let res_scale = sqrt(f32(n) / 64.0);
        let factor = exp(-src_u.strength * 8.0 * res_scale * w_g * src_u.dt);
        w.w = max(w.w * factor, P_MIN * 2.0);
        w.x = max(w.x * (0.5 + 0.5 * factor), RHO_MIN * 2.0);
    } else if src_u.mode == 7u {
        // LMB Fuel brush: paint rich premixed combustible gas without disturbing pressure/shockwaves.
        let alpha = 1.0 - exp(-52.0 * max(src_u.strength, 0.3) * w_g * src_u.dt);
        sp.x = mix(sp.x, w.x, alpha);
    } else if src_u.mode == 8u {
        // RMB Spark/Ignite: crisp high-temperature ignition spot (~1350 K) that launches a detonation wave in fuel.
        let target_p = w.x * P_AMB * mix(1.0, 4.6, w_g);
        w.w = max(w.w, target_p);
    }
    if any(w != w_before) || any(sp != sp_before) {
        let w_safe = enforce_prim_bounds(w);
        u_rw[idx] = prim_to_cons(w_safe);
        sp_rw[idx] = vec2<f32>(clamp(sp.x, 0.0, w_safe.x), sp.y);
    }
}

@group(0) @binding(3) var<uniform> em_u: EmitterUniform;

@compute @workgroup_size(16, 16)
fn euler_apply_emitters(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = ep.vel_n;
    let count = min(em_u.count, 32u);
    if count == 0u || gid.x >= n || gid.y >= n {
        return;
    }
    let vis_idx = gid.y * n + gid.x;
    if solid_src_f[vis_idx] >= FULL_SOLID {
        return;
    }
    let idx = (gid.y + ep.pad) * ep.total_n + (gid.x + ep.pad);
    let p = vec2<f32>((f32(gid.x) + 0.5) * ep.dx, (f32(gid.y) + 0.5) * ep.dx);
    var w = cons_to_prim(u_rw[idx]);
    var sp = sp_rw[idx];
    var touched = false;
    for (var k = 0u; k < count; k += 1u) {
        let e = em_u.emitters[k];
        if e.geom_heat.w < 0.5 {
            continue;
        }
        let mod_mode = u32(round(max(e.mod_ctrl.x, 0.0)));
        let is_one_shot = mod_mode == 1u;
        let one_shot_elapsed = em_u.sim_time - e.mod_extra.x;
        if is_one_shot && (one_shot_elapsed < 0.0 || one_shot_elapsed >= em_u.one_shot_window) {
            continue;
        }
        if mod_mode == 2u {
            let freq = emitter_mod_freq(e.mod_ctrl.y);
            let duty = emitter_mod_duty(e.mod_ctrl.w);
            if fract(em_u.sim_time * freq + e.mod_ctrl.z) >= duty {
                continue;
            }
        }
        let jpwr = length(e.pos_dir.zw);
        let heat = e.geom_heat.z;
        let is_fuel = u32(round(e.geom_heat.y)) == 2u && e.color_rate.w > 1e-4;
        if jpwr < 1e-4 && abs(heat) < 1e-4 && !is_fuel && !is_one_shot {
            continue;
        }
        let r = max(e.geom_heat.x, ep.dx);
        let rel = p - e.pos_dir.xy;
        let d = length(rel);
        if d >= r * 2.5 {
            continue;
        }
        let wg = exp(-d * d / (r * r * 0.45));

        if mod_mode == 3u {
            // Coherent sinusoidal exact-isentropic acoustic source (zero entropy generation,
            // zero DC drift, transparent linear superposition for slits & phased arrays):
            // rho_new = rho_old * (p_new / p_old)^(1/gamma) preserves p / rho^gamma identically.
            let freq = emitter_mod_freq(e.mod_ctrl.y);
            let phase = 6.2831853 * (em_u.sim_time * freq + e.mod_ctrl.z);
            let osc = sin(phase);
            if abs(heat) >= 1e-4 {
                let p_old = max(w.w, P_MIN * 2.0);
                let dp = abs(heat) * 15.5 * osc * wg * em_u.dt;
                let p_new = max(p_old + dp, P_MIN * 2.0);
                let rho_step = w.x * pow(p_new / p_old, 1.0 / GAMMA);
                let rho_iso = RHO_AMB * pow(p_new / P_AMB, 1.0 / GAMMA);
                w.w = p_new;
                w.x = max(mix(rho_step, rho_iso, 0.35 * wg), RHO_MIN * 2.0);
                touched = true;
            }
            if jpwr >= 1e-4 {
                let ac_alpha = 1.0 - exp(-26.0 * wg * em_u.dt);
                let tv = e.pos_dir.zw * (osc * 0.75);
                w.y = mix(w.y, tv.x, ac_alpha);
                w.z = mix(w.z, tv.y, ac_alpha);
                touched = true;
            }
            continue;
        }

        if is_one_shot {
            // Directional pre-detonator: fires for the per-emitter one-shot window starting at
            // its armed sim time, launching a supersonic forward blast + trailing inert purge.
            let dir = select(vec2<f32>(1.0, 0.0), e.pos_dir.zw / max(jpwr, 1e-4), jpwr > 1e-4);
            let fwd = dot(rel, dir);
            let k_alpha = 1.0 - exp(-64.0 * wg * em_u.dt);
            if fwd >= 0.0 {
                // High-pressure supersonic forward detonation initiator
                let kick_v = dir * 2.8;
                w.y = mix(w.y, kick_v.x, k_alpha);
                w.z = mix(w.z, kick_v.y, k_alpha);
                let target_theta = clamp(1.0 + max(heat, 1.5) * 2.2, 3.6, 5.5);
                let target_rho = clamp(max(w.x, 2.2), RHO_MIN, RHO_MAX);
                let tp = max(target_rho * P_AMB * target_theta, P_MIN * 2.0);
                w.x = mix(w.x, target_rho, k_alpha * 0.75);
                w.w = mix(w.w, max(w.w, tp), k_alpha);
            } else {
                // Trailing inert nitrogen-curtain purge blocks backward detonation propagation.
                sp.x = mix(sp.x, 0.0, 1.0 - exp(-90.0 * wg * em_u.dt));
                w.x = mix(w.x, RHO_AMB, k_alpha * 0.7);
                w.w = mix(w.w, P_AMB, k_alpha * 0.7);
            }
            touched = true;
            continue;
        }

        let alpha = 1.0 - exp(-26.0 * wg * em_u.dt);
        if is_fuel && heat < -1e-4 {
            // Cold pressurized premixed micro-injector with back-pressure check-valve (RDE):
            // 1) Closes cleanly under passing detonation overpressure (valve -> 0).
            // 2) Reopens in the low-pressure expansion wake, flushing hot exhaust down to cold
            //    ambient temperature (theta -> 1.0) via ideal-gas density recovery.
            // 3) Gates fuel injection on cold_gate (theta < T_IGN_REL) so fresh premix forms a
            //    clean unburned refill wedge instead of locking into a hot standing flame.
            let cool_mag = -heat;
            let p_inj = P_AMB * (1.05 + 0.45 * cool_mag);
            let valve = 1.0 - smoothstep(p_inj * 0.95, p_inj * 1.45, w.w);
            if valve > 1e-3 {
                let v_alpha = (1.0 - exp(-72.0 * wg * em_u.dt)) * valve;
                let cur_theta = clamp(w.w / max(w.x * P_AMB, 1e-5), 0.35, 12.0);
                let next_theta = mix(cur_theta, 1.0, v_alpha * 0.92);
                let next_p = mix(w.w, p_inj, v_alpha * 0.72);
                w.w = max(next_p, P_MIN);
                w.x = max(next_p / max(P_AMB * next_theta, 1e-4), RHO_MIN);
                if jpwr >= 1e-4 {
                    let tv = e.pos_dir.zw * 1.15;
                    w.y = mix(w.y, tv.x, v_alpha * 0.75);
                    w.z = mix(w.z, tv.y, v_alpha * 0.75);
                }
                let cold_gate = 1.0 - smoothstep(1.18, 1.42, next_theta);
                let target_yf = clamp(e.color_rate.w * 0.92, 0.0, 1.0);
                sp.x = mix(sp.x, w.x * target_yf, v_alpha * cold_gate);
                touched = true;
            }
            continue;
        }

        if jpwr >= 1e-4 {
            let tv = e.pos_dir.zw * 1.45;
            w.y = mix(w.y, tv.x, alpha);
            w.z = mix(w.z, tv.y, alpha);
            w.w = mix(w.w, P_AMB * (1.0 + 0.8 * jpwr), alpha * 0.55);
            touched = true;
        }
        if is_fuel {
            let target_yf = clamp(e.color_rate.w * 0.85, 0.0, 1.0);
            let f_alpha = 1.0 - exp(-42.0 * wg * em_u.dt);
            sp.x = mix(sp.x, w.x * target_yf, f_alpha);
            touched = true;
        }
        if abs(heat) >= 1e-4 {
            if heat > 0.0 {
                // Combustor pilot / heater: raises pressure & temperature up to theta ~ 3.2..4.5
                // without stripping density, keeping choked supersonic mass flow strong.
                let target_theta = clamp(1.0 + heat * 1.9, 1.0, 4.8);
                let tp = max(max(w.x * P_AMB * target_theta, P_AMB * (1.0 + heat * 1.8)), P_MIN * 2.0);
                let h_alpha = 1.0 - exp(-36.0 * wg * em_u.dt);
                w.w = mix(w.w, max(w.w, tp), h_alpha);
            } else {
                let tp = max(P_AMB * max(1.0 + heat * 0.28, 0.15), P_MIN * 2.0);
                w.w = mix(w.w, tp, alpha);
            }
            touched = true;
        }
    }
    if touched {
        let w_safe = enforce_prim_bounds(w);
        u_rw[idx] = prim_to_cons(w_safe);
        sp_rw[idx] = vec2<f32>(clamp(sp.x, 0.0, w_safe.x), sp.y);
    }
}

// --- Sync conserved Euler state to shared display/tracer/stats buffers (7 storage buffers <= 8 limit) ---
@group(0) @binding(1) var<storage, read> u_sync: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> solid_sync: array<f32>;
@group(0) @binding(3) var<storage, read_write> u_mac: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_mac: array<f32>;
@group(0) @binding(5) var<storage, read_write> p_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> temp_out: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> sp_sync: array<vec2<f32>>;

fn face_avg_vel(ia: u32, ja: u32, ib: u32, jb: u32, is_x: bool) -> f32 {
    let n = ep.vel_n;
    if solid_sync[ja * n + ia] >= FULL_SOLID || solid_sync[jb * n + ib] >= FULL_SOLID {
        return 0.0;
    }
    let ga = (ja + ep.pad) * ep.total_n + (ia + ep.pad);
    let gb = (jb + ep.pad) * ep.total_n + (ib + ep.pad);
    let wa = cons_to_prim(u_sync[ga]);
    let wb = cons_to_prim(u_sync[gb]);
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
            let g = (j + ep.pad) * ep.total_n + (i + ep.pad);
            let w = cons_to_prim(u_sync[g]);
            let mach = length(w.yz) / max(sound_speed(w), 1e-4);
            let t_rel = clamp(w.w / (w.x * P_AMB) - 1.0, -0.99, 12.0);
            let sp = sp_sync[g];
            let y_f = clamp(sp.x / max(w.x, RHO_MIN), 0.0, 1.0);
            let burn = max(sp.y, 0.0);
            // Signed w channel: >0 active combustion/detonation front, <0 unburned premixed fuel.
            let packed_fb = select(-y_f, burn, burn > 0.02);
            p_out[idx] = w.w - P_AMB;
            temp_out[idx] = vec4<f32>(t_rel, w.x - RHO_AMB, mach, packed_fb);
        }
    }
    if i <= n && j < n {
        let ia = select(i - 1u, 0u, i == 0u);
        let ib = min(i, n - 1u);
        u_mac[j * (n + 1u) + i] = face_avg_vel(ia, j, ib, j, true);
    }
    if i < n && j <= n {
        let ja = select(j - 1u, 0u, j == 0u);
        let jb = min(j, n - 1u);
        v_mac[j * n + i] = face_avg_vel(i, ja, i, jb, false);
    }
}
