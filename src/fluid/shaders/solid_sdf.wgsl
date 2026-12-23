// Shared 48-byte rigid-body solid shape protocol & analytic SDFs (single source of truth
// prepended to solid.wgsl, display.wgsl, and compressible.wgsl).
const FULL_SOLID: f32 = 0.98;

struct ShapeGpu {
    geom: vec4<f32>,       // (cx, cy, p0, p1)
    xform: vec4<f32>,      // (cos_a, sin_a, vx, vy)
    kind_flags: vec4<u32>, // (kind: 0=none,1=circle,2=rect,3=capsule,4=wedge,5=airfoil, flags: bit0=sel, aux, pad)
};

struct SolidUniform {
    vel_n: u32,
    tracer_n: u32,
    dt: f32,
    dx: f32,
    tau_land: f32,
    tau_drag: f32,
    shape_count: u32,
    moving_flag: u32,
    preview: ShapeGpu,
    shapes: array<ShapeGpu, 64>,
};

fn shape_to_local(p: vec2<f32>, s: ShapeGpu) -> vec2<f32> {
    let rel = p - s.geom.xy;
    let c = s.xform.x;
    let sn = s.xform.y;
    return vec2<f32>(c * rel.x + sn * rel.y, -sn * rel.x + c * rel.y);
}

fn shape_sdf(p: vec2<f32>, s: ShapeGpu) -> f32 {
    let kind = s.kind_flags.x;
    if kind == 0u {
        return 1e6;
    }
    let p0 = s.geom.z;
    let p1 = s.geom.w;
    if kind == 1u {
        return length(p - s.geom.xy) - p0;
    }
    let l = shape_to_local(p, s);
    if kind == 2u {
        let q = abs(l) - vec2<f32>(p0, p1);
        return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0);
    }
    if kind == 3u {
        let q = vec2<f32>(l.x - clamp(l.x, -p0, p0), l.y);
        return length(q) - p1;
    }
    if kind == 4u {
        let e = vec2<f32>(2.0 * p0, p1);
        let w = vec2<f32>(l.x + p0, abs(l.y));
        let t = clamp(dot(w, e) / max(dot(e, e), 1e-8), 0.0, 1.0);
        let d_sl = length(w - e * t);
        let d_bk = length(vec2<f32>(l.x - p0, max(abs(l.y) - p1, 0.0)));
        let inside = (w.y * e.x - w.x * e.y <= 0.0) && (l.x <= p0);
        let d = min(d_sl, d_bk);
        return select(d, -d, inside);
    }
    if kind == 5u {
        let chord = max(2.0 * p0, 1e-4);
        if l.x < -p0 {
            return length(vec2<f32>(l.x + p0, l.y));
        }
        if l.x > p0 {
            return length(vec2<f32>(l.x - p0, l.y));
        }
        let u = clamp((l.x + p0) / chord, 0.0, 1.0);
        let sq = sqrt(max(u, 1e-6));
        let u2 = u * u;
        let u3 = u2 * u;
        let u4 = u2 * u2;
        let yt = (p1 / 0.10) * (0.2969 * sq - 0.1260 * u - 0.3516 * u2 + 0.2843 * u3 - 0.1036 * u4);
        let dydx = (p1 / (0.10 * chord))
            * (0.14845 / max(sq, 0.03) - 0.1260 - 0.7032 * u + 0.8529 * u2 - 0.4144 * u3);
        let d_surf = (abs(l.y) - yt) * inverseSqrt(1.0 + dydx * dydx);
        if d_surf < 0.0 {
            return max(d_surf, -min(l.x + p0, p0 - l.x));
        }
        return d_surf;
    }
    return 1e6;
}
