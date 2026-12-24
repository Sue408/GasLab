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
@group(0) @binding(1) var<storage, read> u_field: array<f32>;
@group(0) @binding(2) var<storage, read> v_field: array<f32>;
// __TRACER_DECLS__
@group(0) @binding(7) var<storage, read> solid_fraction: array<f32>;
@group(0) @binding(8) var<uniform> bc: BoundaryUniform;
@group(0) @binding(9) var<storage, read> temp_field: array<vec4<f32>>;

// __SYM_SAMPLE__

fn cubic_mono_4(
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    c3: vec4<f32>,
    s: SymSpan4,
) -> vec4<f32> {
    let raw = (c0 * s.w0 + c3 * s.w3) + (c1 * s.w1 + c2 * s.w2);
    return clamp(raw, min(c1, c2), max(c1, c2));
}

fn sample_tracer_in_bilinear_rel(rel: vec2<f32>) -> vec4<f32> {
    let tn = params.tracer_n;
    let sx = sym_cell_span(rel.x * f32(tn), tn);
    let sy = sym_cell_span(rel.y * f32(tn), tn);
    let r0 = tr_in_load(sy.i0 * tn + sx.i0) * sx.w0 + tr_in_load(sy.i0 * tn + sx.i1) * sx.w1;
    let r1 = tr_in_load(sy.i1 * tn + sx.i0) * sx.w0 + tr_in_load(sy.i1 * tn + sx.i1) * sx.w1;
    return r0 * sy.w0 + r1 * sy.w1;
}

fn sample_tracer_in_cubic_rel(rel: vec2<f32>) -> vec4<f32> {
    let tn = params.tracer_n;
    let sx = sym_cell_span4(rel.x * f32(tn), tn);
    let sy = sym_cell_span4(rel.y * f32(tn), tn);
    let y0 = sy.i0 * tn;
    let y1 = sy.i1 * tn;
    let y2 = sy.i2 * tn;
    let y3 = sy.i3 * tn;
    let r0 = cubic_mono_4(
        tr_in_load(y0 + sx.i0),
        tr_in_load(y0 + sx.i1),
        tr_in_load(y0 + sx.i2),
        tr_in_load(y0 + sx.i3),
        sx,
    );
    let r1 = cubic_mono_4(
        tr_in_load(y1 + sx.i0),
        tr_in_load(y1 + sx.i1),
        tr_in_load(y1 + sx.i2),
        tr_in_load(y1 + sx.i3),
        sx,
    );
    let r2 = cubic_mono_4(
        tr_in_load(y2 + sx.i0),
        tr_in_load(y2 + sx.i1),
        tr_in_load(y2 + sx.i2),
        tr_in_load(y2 + sx.i3),
        sx,
    );
    let r3 = cubic_mono_4(
        tr_in_load(y3 + sx.i0),
        tr_in_load(y3 + sx.i1),
        tr_in_load(y3 + sx.i2),
        tr_in_load(y3 + sx.i3),
        sx,
    );
    return cubic_mono_4(r0, r1, r2, r3, sy);
}

fn sample_tracer_hat_cubic_rel(rel: vec2<f32>) -> vec4<f32> {
    let tn = params.tracer_n;
    let sx = sym_cell_span4(rel.x * f32(tn), tn);
    let sy = sym_cell_span4(rel.y * f32(tn), tn);
    let y0 = sy.i0 * tn;
    let y1 = sy.i1 * tn;
    let y2 = sy.i2 * tn;
    let y3 = sy.i3 * tn;
    let r0 = cubic_mono_4(
        tr_hat_load(y0 + sx.i0),
        tr_hat_load(y0 + sx.i1),
        tr_hat_load(y0 + sx.i2),
        tr_hat_load(y0 + sx.i3),
        sx,
    );
    let r1 = cubic_mono_4(
        tr_hat_load(y1 + sx.i0),
        tr_hat_load(y1 + sx.i1),
        tr_hat_load(y1 + sx.i2),
        tr_hat_load(y1 + sx.i3),
        sx,
    );
    let r2 = cubic_mono_4(
        tr_hat_load(y2 + sx.i0),
        tr_hat_load(y2 + sx.i1),
        tr_hat_load(y2 + sx.i2),
        tr_hat_load(y2 + sx.i3),
        sx,
    );
    let r3 = cubic_mono_4(
        tr_hat_load(y3 + sx.i0),
        tr_hat_load(y3 + sx.i1),
        tr_hat_load(y3 + sx.i2),
        tr_hat_load(y3 + sx.i3),
        sx,
    );
    return cubic_mono_4(r0, r1, r2, r3, sy);
}

@compute @workgroup_size(16, 16)
fn advect_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tn = params.tracer_n;
    if gid.x >= tn || gid.y >= tn {
        return;
    }
    let tdx = 1.0 / f32(tn);
    let half_tn = 0.5 * f32(tn);
    let rel = vec2<f32>((f32(gid.x) - half_tn + 0.5) * tdx, (f32(gid.y) - half_tn + 0.5) * tdx);
    let raw_back = trace_rk2_rel(rel, params.dt);
    if crossed_open_edge_rel(raw_back) {
        tr_hat_store(gid.y * tn + gid.x, vec4<f32>(0.0));
    } else {
        tr_hat_store(gid.y * tn + gid.x, sample_tracer_in_cubic_rel(clamp(raw_back, vec2<f32>(-0.5), vec2<f32>(0.5))));
    }
}

@compute @workgroup_size(16, 16)
fn advect_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tn = params.tracer_n;
    if gid.x >= tn || gid.y >= tn {
        return;
    }
    let tdx = 1.0 / f32(tn);
    let half_tn = 0.5 * f32(tn);
    let rel = vec2<f32>((f32(gid.x) - half_tn + 0.5) * tdx, (f32(gid.y) - half_tn + 0.5) * tdx);
    let raw_fwd = trace_rk2_rel(rel, -params.dt);
    if crossed_open_edge_rel(raw_fwd) {
        tr_back_store(gid.y * tn + gid.x, tr_in_load(gid.y * tn + gid.x));
    } else {
        tr_back_store(gid.y * tn + gid.x, sample_tracer_hat_cubic_rel(clamp(raw_fwd, vec2<f32>(-0.5), vec2<f32>(0.5))));
    }
}

@compute @workgroup_size(16, 16)
fn maccormack_combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tn = params.tracer_n;
    if gid.x >= tn || gid.y >= tn {
        return;
    }
    let idx = gid.y * tn + gid.x;
    let tdx = 1.0 / f32(tn);
    let half_tn = 0.5 * f32(tn);
    let rel = vec2<f32>((f32(gid.x) - half_tn + 0.5) * tdx, (f32(gid.y) - half_tn + 0.5) * tdx);
    if is_solid_rel(rel) {
        tr_out_store(idx, vec4<f32>(0.0));
        return;
    }
    let raw_back = trace_rk2_rel(rel, params.dt);
    if crossed_open_edge_rel(raw_back) {
        tr_out_store(idx, vec4<f32>(0.0));
        return;
    }
    let back = clamp(raw_back, vec2<f32>(-0.5), vec2<f32>(0.5));
    let sx = sym_cell_span(back.x * f32(tn), tn);
    let sy = sym_cell_span(back.y * f32(tn), tn);

    let c00 = tr_in_load(sy.i0 * tn + sx.i0);
    let c10 = tr_in_load(sy.i0 * tn + sx.i1);
    let c01 = tr_in_load(sy.i1 * tn + sx.i0);
    let c11 = tr_in_load(sy.i1 * tn + sx.i1);
    let lo = min(min(c00, c10), min(c01, c11));
    let hi = max(max(c00, c10), max(c01, c11));

    let phi_corr = tr_hat_load(idx) + 0.5 * (tr_in_load(idx) - tr_back_load(idx));
    let clamped = clamp(phi_corr, lo, hi);

    // OKLab-safe bounds: smoke & L are non-negative; signed a, b keep full negative/positive range.
    var smoke = max(0.0, clamped.w);
    var l_pre = clamp(clamped.x, 0.0, smoke);
    let max_ab = 0.45 * smoke;
    var a_pre = clamp(clamped.y, -max_ab, max_ab);
    var b_pre = clamp(clamped.z, -max_ab, max_ab);

    // Subtle charcoal soot from active combustion (kept light so fire stays crisp & colored dye stays clean).
    let vn = params.vel_n;
    let si = sym_cell_idx(rel.x, vn);
    let sj = sym_cell_idx(rel.y, vn);
    let burn_rate = select(max(temp_field[sj * vn + si].z, 0.0), 0.0, params.solver_mode == 1u);
    if burn_rate > 0.02 && smoke < 0.60 {
        let soot_add = min(0.60 - smoke, burn_rate * params.dt * 0.24);
        l_pre += 0.24 * soot_add;
        a_pre += 0.004 * soot_add;
        b_pre += 0.008 * soot_add;
        smoke += soot_add;
    }

    if smoke < 1e-6 {
        tr_out_store(idx, vec4<f32>(0.0));
        return;
    }
    tr_out_store(idx, vec4<f32>(l_pre, a_pre, b_pre, smoke));
}

@compute @workgroup_size(16, 16)
fn advect_single_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tn = params.tracer_n;
    if gid.x >= tn || gid.y >= tn {
        return;
    }
    let idx = gid.y * tn + gid.x;
    let tdx = 1.0 / f32(tn);
    let half_tn = 0.5 * f32(tn);
    let rel = vec2<f32>((f32(gid.x) - half_tn + 0.5) * tdx, (f32(gid.y) - half_tn + 0.5) * tdx);
    if is_solid_rel(rel) {
        tr_out_store(idx, vec4<f32>(0.0));
        return;
    }
    let raw_back = trace_rk2_rel(rel, params.dt);
    if crossed_open_edge_rel(raw_back) {
        tr_out_store(idx, vec4<f32>(0.0));
        return;
    }
    let sampled = sample_tracer_in_bilinear_rel(clamp(raw_back, vec2<f32>(-0.5), vec2<f32>(0.5)));
    var smoke = max(0.0, sampled.w);
    var l_pre = clamp(sampled.x, 0.0, smoke);
    let max_ab = 0.45 * smoke;
    var a_pre = clamp(sampled.y, -max_ab, max_ab);
    var b_pre = clamp(sampled.z, -max_ab, max_ab);

    let vn = params.vel_n;
    let si = sym_cell_idx(rel.x, vn);
    let sj = sym_cell_idx(rel.y, vn);
    let burn_rate = select(max(temp_field[sj * vn + si].z, 0.0), 0.0, params.solver_mode == 1u);
    if burn_rate > 0.02 && smoke < 0.60 {
        let soot_add = min(0.60 - smoke, burn_rate * params.dt * 0.24);
        l_pre += 0.24 * soot_add;
        a_pre += 0.004 * soot_add;
        b_pre += 0.008 * soot_add;
        smoke += soot_add;
    }
    if smoke < 1e-6 {
        tr_out_store(idx, vec4<f32>(0.0));
        return;
    }
    tr_out_store(idx, vec4<f32>(l_pre, a_pre, b_pre, smoke));
}
