// Shared symmetric-grid sampling, open-boundary helpers, and solid lookup.
// Injected into advect_velocity.wgsl, dye_bfecc.wgsl, and thermal.wgsl after their bindings.

struct SymSpan {
    i0: u32,
    i1: u32,
    w0: f32,
    w1: f32,
};

struct SymSpan4 {
    i0: u32,
    i1: u32,
    i2: u32,
    i3: u32,
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
};

fn catmull_rom_weights_pair(om: f32, t: f32) -> vec4<f32> {
    let t2 = t * t;
    let om2 = om * om;
    return vec4<f32>(
        -0.5 * t * om2,
        om * (1.0 + t - 1.5 * t2),
        t * (1.0 + om - 1.5 * om2),
        -0.5 * om * t2,
    );
}

fn sym_cell_span4(off: f32, n: u32) -> SymSpan4 {
    let h = n >> 1u;
    let abs_off = abs(off);
    if abs_off <= 0.5 {
        let i0 = select(0u, h - 2u, h >= 2u);
        let i3 = min(h + 1u, n - 1u);
        let w = catmull_rom_weights_pair(0.5 - off, 0.5 + off);
        return SymSpan4(i0, h - 1u, h, i3, w.x, w.y, w.z, w.w);
    }
    let a = clamp(abs_off - 0.5, 0.0, f32(h - 1u));
    let k = min(u32(floor(a)), h - 1u);
    let frac = a - f32(k);
    let w = catmull_rom_weights_pair(1.0 - frac, frac);
    if off >= 0.0 {
        let i0 = h + k - 1u;
        let i1 = h + k;
        let i2 = min(h + k + 1u, n - 1u);
        let i3 = min(h + k + 2u, n - 1u);
        return SymSpan4(i0, i1, i2, i3, w.x, w.y, w.z, w.w);
    }
    let i0 = h - k;
    let i1 = (h - 1u) - k;
    let i2 = (h - 1u) - min(k + 1u, h - 1u);
    let i3 = (h - 1u) - min(k + 2u, h - 1u);
    return SymSpan4(i0, i1, i2, i3, w.x, w.y, w.z, w.w);
}

fn sym_cell_idx(rel: f32, n: u32) -> u32 {
    let h = n >> 1u;
    let a = min(u32(floor(abs(rel) * f32(n))), h - 1u);
    return select((h - 1u) - a, h + a, rel >= 0.0);
}

fn sym_cell_span(off: f32, n: u32) -> SymSpan {
    let h = n >> 1u;
    let abs_off = abs(off);
    if abs_off <= 0.5 {
        return SymSpan(h - 1u, h, 0.5 - off, 0.5 + off);
    }
    let a = clamp(abs_off - 0.5, 0.0, f32(h - 1u));
    let k = min(u32(floor(a)), h - 1u);
    let k1 = min(k + 1u, h - 1u);
    let frac = a - f32(k);
    if off >= 0.0 {
        return SymSpan(h + k, h + k1, 1.0 - frac, frac);
    }
    return SymSpan((h - 1u) - k, (h - 1u) - k1, 1.0 - frac, frac);
}

fn sym_face_span(off: f32, n: u32) -> SymSpan {
    let h = n >> 1u;
    let a = clamp(abs(off), 0.0, f32(h));
    let k = min(u32(floor(a)), h);
    let k1 = min(k + 1u, h);
    let frac = a - f32(k);
    if off >= 0.0 {
        return SymSpan(h + k, h + k1, 1.0 - frac, frac);
    }
    return SymSpan(h - k, h - k1, 1.0 - frac, frac);
}

fn edge_bin_rel(edge: u32, rel_t: f32) -> f32 {
    let a = min(u32(floor(abs(rel_t) * 64.0)), 31u);
    let k = select(31u - a, 32u + a, rel_t >= 0.0);
    let raw = bc.bins[k][edge];
    if raw > 0.0 && (bc.flags & 1u) == 0u {
        return 0.0;
    }
    return raw;
}

fn is_open_edge_rel(edge: u32, rel_t: f32) -> bool {
    let a = min(u32(floor(abs(rel_t) * 64.0)), 31u);
    let k = select(31u - a, 32u + a, rel_t >= 0.0);
    let raw = bc.bins[k][edge];
    return raw < 0.0 || (raw > 0.0 && (bc.flags & 1u) != 0u);
}

fn crossed_open_edge_rel(rel: vec2<f32>) -> bool {
    return (rel.x < -0.5 && is_open_edge_rel(0u, rel.y))
        || (rel.x > 0.5 && is_open_edge_rel(1u, rel.y))
        || (rel.y < -0.5 && is_open_edge_rel(2u, rel.x))
        || (rel.y > 0.5 && is_open_edge_rel(3u, rel.x));
}

fn is_solid_cell(i: u32, j: u32) -> bool {
    return solid_fraction[j * params.vel_n + i] >= params.full_solid;
}

fn is_solid_rel(rel: vec2<f32>) -> bool {
    let n = params.vel_n;
    return is_solid_cell(sym_cell_idx(rel.x, n), sym_cell_idx(rel.y, n));
}

fn sample_u_rel(rel: vec2<f32>) -> f32 {
    let n = params.vel_n;
    let sx = sym_face_span(rel.x * f32(n), n);
    let sy = sym_cell_span(rel.y * f32(n), n);
    let stride = n + 1u;
    let r0 = u_field[sy.i0 * stride + sx.i0] * sx.w0 + u_field[sy.i0 * stride + sx.i1] * sx.w1;
    let r1 = u_field[sy.i1 * stride + sx.i0] * sx.w0 + u_field[sy.i1 * stride + sx.i1] * sx.w1;
    return r0 * sy.w0 + r1 * sy.w1;
}

fn sample_v_rel(rel: vec2<f32>) -> f32 {
    let n = params.vel_n;
    let sx = sym_cell_span(rel.x * f32(n), n);
    let sy = sym_face_span(rel.y * f32(n), n);
    let r0 = v_field[sy.i0 * n + sx.i0] * sx.w0 + v_field[sy.i0 * n + sx.i1] * sx.w1;
    let r1 = v_field[sy.i1 * n + sx.i0] * sx.w0 + v_field[sy.i1 * n + sx.i1] * sx.w1;
    return r0 * sy.w0 + r1 * sy.w1;
}

fn sample_vel_rel(rel: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(sample_u_rel(rel), sample_v_rel(rel));
}

fn trace_rk2_rel(rel: vec2<f32>, dt: f32) -> vec2<f32> {
    let v0 = sample_vel_rel(rel);
    let mid_raw = rel - 0.5 * dt * v0;
    let mid = clamp(mid_raw, vec2<f32>(-0.5), vec2<f32>(0.5));
    if is_solid_rel(mid) {
        return rel;
    }
    let vm = sample_vel_rel(mid);
    let back_raw = rel - dt * vm;
    let back = clamp(back_raw, vec2<f32>(-0.5), vec2<f32>(0.5));
    return select(back_raw, mid, is_solid_rel(back));
}
