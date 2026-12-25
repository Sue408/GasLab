// Prepended at runtime with SOLID_SDF_WGSL (ShapeGpu, SolidUniform, shape_sdf).
// Real-time 2D aerodynamic surface force & pitching torque integration per rigid solid shape.
// Dispatched as (shape_count, 1, 1) workgroups of 64 threads; each thread integrates 2 contour
// quadrature points (128 samples per shape) using analytic outward normals and bilinear field
// sampling just outside the solid anti-aliasing halo (1.75 * dx).

const PI: f32 = 3.14159265;
const TAU: f32 = 6.28318530;
const SAMPLES_PER_SHAPE: u32 = 128u;

struct ForceParams {
    vel_n: u32,
    shape_count: u32,
    dx: f32,
    viscosity: f32,
};

@group(0) @binding(0) var<uniform> fp: ForceParams;
@group(0) @binding(1) var<uniform> solid_u: SolidUniform;
@group(0) @binding(2) var<storage, read> p_field: array<f32>;
@group(0) @binding(3) var<storage, read> u_field: array<f32>;
@group(0) @binding(4) var<storage, read> v_field: array<f32>;
@group(0) @binding(5) var<storage, read> solid_frac: array<f32>;
@group(0) @binding(6) var<storage, read_write> forces_out: array<vec4<f32>>;

var<workgroup> sh_acc: array<vec4<f32>, 64>;

fn sample_cell_bilerp(buf_kind: u32, uv: vec2<f32>) -> f32 {
    let n = i32(fp.vel_n);
    let nf = f32(fp.vel_n);
    let gx = clamp(uv.x * nf - 0.5, 0.0, nf - 1.0001);
    let gy = clamp(uv.y * nf - 0.5, 0.0, nf - 1.0001);
    let i0 = i32(floor(gx));
    let j0 = i32(floor(gy));
    let i1 = min(i0 + 1, n - 1);
    let j1 = min(j0 + 1, n - 1);
    let fx = gx - f32(i0);
    let fy = gy - f32(j0);
    let nu = fp.vel_n;
    let idx00 = u32(j0) * nu + u32(i0);
    let idx10 = u32(j0) * nu + u32(i1);
    let idx01 = u32(j1) * nu + u32(i0);
    let idx11 = u32(j1) * nu + u32(i1);
    if buf_kind == 0u {
        let a = mix(p_field[idx00], p_field[idx10], fx);
        let b = mix(p_field[idx01], p_field[idx11], fx);
        return mix(a, b, fy);
    }
    let a = mix(solid_frac[idx00], solid_frac[idx10], fx);
    let b = mix(solid_frac[idx01], solid_frac[idx11], fx);
    return mix(a, b, fy);
}

fn sample_vel_mac(uv: vec2<f32>) -> vec2<f32> {
    let n = i32(fp.vel_n);
    let nf = f32(fp.vel_n);
    let nu = fp.vel_n;
    // u faces: (n + 1) x n at (i * dx, (j + 0.5) * dx)
    let ux = clamp(uv.x * nf, 0.0, nf - 0.0001);
    let uy = clamp(uv.y * nf - 0.5, 0.0, nf - 1.0001);
    let ui0 = i32(floor(ux));
    let uj0 = i32(floor(uy));
    let ui1 = min(ui0 + 1, n);
    let uj1 = min(uj0 + 1, n - 1);
    let ufx = ux - f32(ui0);
    let ufy = uy - f32(uj0);
    let u00 = u_field[u32(uj0) * (nu + 1u) + u32(ui0)];
    let u10 = u_field[u32(uj0) * (nu + 1u) + u32(ui1)];
    let u01 = u_field[u32(uj1) * (nu + 1u) + u32(ui0)];
    let u11 = u_field[u32(uj1) * (nu + 1u) + u32(ui1)];
    let u_val = mix(mix(u00, u10, ufx), mix(u01, u11, ufx), ufy);

    // v faces: n x (n + 1) at ((i + 0.5) * dx, j * dx)
    let vx = clamp(uv.x * nf - 0.5, 0.0, nf - 1.0001);
    let vy = clamp(uv.y * nf, 0.0, nf - 0.0001);
    let vi0 = i32(floor(vx));
    let vj0 = i32(floor(vy));
    let vi1 = min(vi0 + 1, n - 1);
    let vj1 = min(vj0 + 1, n);
    let vfx = vx - f32(vi0);
    let vfy = vy - f32(vj0);
    let v00 = v_field[u32(vj0) * nu + u32(vi0)];
    let v10 = v_field[u32(vj0) * nu + u32(vi1)];
    let v01 = v_field[u32(vj1) * nu + u32(vi0)];
    let v11 = v_field[u32(vj1) * nu + u32(vi1)];
    let v_val = mix(mix(v00, v10, vfx), mix(v01, v11, vfx), vfy);
    return vec2<f32>(u_val, v_val);
}

struct ContourSample {
    local_p: vec2<f32>,
    local_n: vec2<f32>,
    ds: f32,
};

fn eval_contour_sample(s: ShapeGpu, k: u32) -> ContourSample {
    let kind = s.kind_flags.x;
    let p0 = max(s.geom.z, 1e-4);
    let p1 = max(s.geom.w, 1e-4);
    let frac = (f32(k) + 0.5) / f32(SAMPLES_PER_SHAPE);

    if kind == 1u {
        // Circle: radius p0
        let a = frac * TAU;
        let n = vec2<f32>(cos(a), sin(a));
        return ContourSample(n * p0, n, (TAU * p0) / f32(SAMPLES_PER_SHAPE));
    }
    if kind == 2u {
        // Oriented rectangle: half-extents (p0, p1)
        let w = 2.0 * p0;
        let h = 2.0 * p1;
        let perim = 2.0 * (w + h);
        let ds = perim / f32(SAMPLES_PER_SHAPE);
        var d = frac * perim;
        if d < w {
            return ContourSample(vec2<f32>(-p0 + d, -p1), vec2<f32>(0.0, -1.0), ds);
        }
        d -= w;
        if d < h {
            return ContourSample(vec2<f32>(p0, -p1 + d), vec2<f32>(1.0, 0.0), ds);
        }
        d -= h;
        if d < w {
            return ContourSample(vec2<f32>(p0 - d, p1), vec2<f32>(0.0, 1.0), ds);
        }
        d -= w;
        return ContourSample(vec2<f32>(-p0, p1 - d), vec2<f32>(-1.0, 0.0), ds);
    }
    if kind == 3u {
        // Capsule: segment half-length p0, radius p1
        let seg = 2.0 * p0;
        let arc = PI * p1;
        let perim = 2.0 * (seg + arc);
        let ds = perim / f32(SAMPLES_PER_SHAPE);
        var d = frac * perim;
        if d < seg {
            return ContourSample(vec2<f32>(-p0 + d, -p1), vec2<f32>(0.0, -1.0), ds);
        }
        d -= seg;
        if d < arc {
            let a = -0.5 * PI + (d / arc) * PI;
            let n = vec2<f32>(cos(a), sin(a));
            return ContourSample(vec2<f32>(p0, 0.0) + n * p1, n, ds);
        }
        d -= arc;
        if d < seg {
            return ContourSample(vec2<f32>(p0 - d, p1), vec2<f32>(0.0, 1.0), ds);
        }
        d -= seg;
        let a = 0.5 * PI + (d / arc) * PI;
        let n = vec2<f32>(cos(a), sin(a));
        return ContourSample(vec2<f32>(-p0, 0.0) + n * p1, n, ds);
    }
    if kind == 4u {
        // Symmetric supersonic wedge: apex (-p0, 0), base (+p0, +-p1)
        let l_slant = length(vec2<f32>(2.0 * p0, p1));
        let l_base = 2.0 * p1;
        let perim = 2.0 * l_slant + l_base;
        let ds = perim / f32(SAMPLES_PER_SHAPE);
        var d = frac * perim;
        if d < l_slant {
            let t = d / l_slant;
            let lp = vec2<f32>(-p0 + 2.0 * p0 * t, -p1 * t);
            let ln = normalize(vec2<f32>(-p1, -2.0 * p0));
            return ContourSample(lp, ln, ds);
        }
        d -= l_slant;
        if d < l_base {
            let lp = vec2<f32>(p0, -p1 + d);
            return ContourSample(lp, vec2<f32>(1.0, 0.0), ds);
        }
        d -= l_base;
        let t = d / l_slant;
        let lp = vec2<f32>(p0 - 2.0 * p0 * t, p1 * (1.0 - t));
        let ln = normalize(vec2<f32>(-p1, 2.0 * p0));
        return ContourSample(lp, ln, ds);
    }
    if kind == 5u {
        // Symmetric NACA 4-digit airfoil: half-chord p0, half-thickness p1
        let half_n = SAMPLES_PER_SHAPE / 2u;
        let is_lower = k >= half_n;
        let m = select(k, k - half_n, is_lower);
        let theta = (f32(m) + 0.5) / f32(half_n) * PI;
        let u = 0.5 * (1.0 - cos(theta));
        let du = 0.5 * sin(theta) * (PI / f32(half_n));
        let chord = 2.0 * p0;
        let sq = sqrt(max(u, 1e-6));
        let u2 = u * u;
        let u3 = u2 * u;
        let u4 = u2 * u2;
        let yt = (p1 / 0.10) * (0.2969 * sq - 0.1260 * u - 0.3516 * u2 + 0.2843 * u3 - 0.1036 * u4);
        let dydx = (p1 / (0.10 * chord))
            * (0.14845 / max(sq, 0.03) - 0.1260 - 0.7032 * u + 0.8529 * u2 - 0.4144 * u3);
        let sgn = select(-1.0, 1.0, is_lower); // upper surface has local y < 0 (up on screen)
        let lp = vec2<f32>(-p0 + u * chord, sgn * yt);
        let inv_n = inverseSqrt(1.0 + dydx * dydx);
        let ln = vec2<f32>(-dydx * inv_n, sgn * inv_n);
        let ds = chord * du * sqrt(1.0 + dydx * dydx);
        return ContourSample(lp, ln, ds);
    }
    return ContourSample(vec2<f32>(0.0), vec2<f32>(1.0, 0.0), 0.0);
}

// Returns (force_xyz, valid_sample_weight). Skipped samples carry zero weight so the
// caller can renormalize the remaining contour arc instead of losing that segment silently.
fn integrate_sample(s: ShapeGpu, k: u32) -> vec4<f32> {
    let cs = eval_contour_sample(s, k);
    if cs.ds <= 0.0 {
        return vec4<f32>(0.0);
    }
    let c = s.xform.x;
    let sn = s.xform.y;
    // Inverse of shape_to_local: world = center + R(a) * local
    let r = vec2<f32>(c * cs.local_p.x - sn * cs.local_p.y, sn * cs.local_p.x + c * cs.local_p.y);
    let wn = normalize(vec2<f32>(c * cs.local_n.x - sn * cs.local_n.y, sn * cs.local_n.x + c * cs.local_n.y));
    let wp = s.geom.xy + r;
    let probe_dist = 1.75 * fp.dx;
    let sp = wp + wn * probe_dist;

    // Skipped contour samples (outside the chamber or buried in an adjacent solid) are
    // counted out of the valid weight so the contour integral is renormalized below.
    if sp.x <= 0.5 * fp.dx || sp.x >= 1.0 - 0.5 * fp.dx || sp.y <= 0.5 * fp.dx || sp.y >= 1.0 - 0.5 * fp.dx {
        return vec4<f32>(0.0);
    }
    if sample_cell_bilerp(1u, sp) >= 0.45 {
        return vec4<f32>(0.0);
    }

    let p_val = sample_cell_bilerp(0u, sp);
    var df = -p_val * wn * cs.ds;

    // Add tangential viscous skin friction when kinematic viscosity is enabled (Low-Mach).
    if fp.viscosity > 1e-7 {
        let v_fluid = sample_vel_mac(sp);
        let omega = bitcast<f32>(s.kind_flags.z);
        let v_wall = s.xform.zw + vec2<f32>(-omega * r.y, omega * r.x);
        let wt = vec2<f32>(-wn.y, wn.x);
        let du_t = dot(v_fluid - v_wall, wt);
        let tau_w = fp.viscosity * (du_t / max(probe_dist, 1e-5));
        df += tau_w * wt * cs.ds;
    }

    // Pitching torque about centroid: positive = nose-up (clockwise in +y-down UV coords).
    let dtau = r.x * df.y - r.y * df.x;
    return vec4<f32>(df.x, df.y, dtau, 1.0);
}

@compute @workgroup_size(64, 1, 1)
fn compute_solid_forces(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let shape_idx = wid.x;
    let tid = lid.x;
    if shape_idx >= 64u {
        return;
    }
    var sum = vec4<f32>(0.0);
    if shape_idx < fp.shape_count {
        let s = solid_u.shapes[shape_idx];
        if s.kind_flags.x != 0u {
            sum += integrate_sample(s, tid);
            sum += integrate_sample(s, tid + 64u);
        }
    }
    sh_acc[tid] = sum;
    workgroupBarrier();

    var stride = 32u;
    loop {
        if stride == 0u {
            break;
        }
        if tid < stride {
            sh_acc[tid] += sh_acc[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if tid == 0u {
        let s = solid_u.shapes[shape_idx];
        let ref_len = select(
            2.0 * max(s.geom.z, s.geom.w),
            2.0 * s.geom.z,
            s.kind_flags.x == 1u || s.kind_flags.x == 4u || s.kind_flags.x == 5u,
        );
        let valid = sh_acc[0].w;
        let scale = select(0.0, f32(SAMPLES_PER_SHAPE) / max(valid, 1.0), valid > 0.5);
        forces_out[shape_idx] = vec4<f32>(sh_acc[0].xyz * scale, ref_len);
    }
}
