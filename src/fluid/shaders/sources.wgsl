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

@group(0) @binding(0) var<uniform> src: SourceUniform;
@group(0) @binding(1) var<storage, read_write> u_field: array<f32>;
@group(0) @binding(2) var<storage, read_write> v_field: array<f32>;
// __TRACER_DECLS__
@group(0) @binding(4) var<storage, read_write> temp_field: array<vec4<f32>>;
@group(0) @binding(5) var<uniform> params: SimParams;

fn segment_dist(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let ab = b - a;
    let denom = dot(ab, ab);
    if denom < 1e-8 {
        return length(p - b);
    }
    let t = clamp(dot(p - a, ab) / denom, 0.0, 1.0);
    return length(p - (a + ab * t));
}

@compute @workgroup_size(16, 16)
fn apply_vel_sources(@builtin(global_invocation_id) gid: vec3<u32>) {
    if src.mode != 1u && src.mode != 3u && src.mode != 6u && src.mode != 7u {
        return;
    }
    let n = params.vel_n;
    let dx = 1.0 / f32(n);
    let r = max(src.radius_uv, dx);
    let inv_r2 = 1.0 / (r * r * 0.55);

    // Tracer adds a subtle breeze along drag; Stir LMB adds strong momentum; Stir RMB absorbs momentum.
    let vel_scale = select(4.5, 48.0, src.mode == 3u) * src.strength;
    let impulse = src.delta_uv * vel_scale;
    let damp_rate = (4.0 + 22.0 * src.strength) * src.dt;

    let i = gid.x;
    let j = gid.y;

    // Interior vertical MAC faces u(i, j)
    if i > 0u && i < n && j < n {
        let p = vec2<f32>(f32(i) * dx, (f32(j) + 0.5) * dx);
        let d = segment_dist(p, src.prev_uv, src.pos_uv);
        if d < r * 2.5 {
            let w = exp(-d * d * inv_r2);
            let idx = j * (n + 1u) + i;
            if src.mode == 6u {
                u_field[idx] *= exp(-w * damp_rate);
            } else {
                u_field[idx] = clamp(u_field[idx] + impulse.x * w, -12.0, 12.0);
            }
        }
    }

    // Interior horizontal MAC faces v(i, j)
    if i < n && j > 0u && j < n {
        let p = vec2<f32>((f32(i) + 0.5) * dx, f32(j) * dx);
        let d = segment_dist(p, src.prev_uv, src.pos_uv);
        if d < r * 2.5 {
            let w = exp(-d * d * inv_r2);
            let idx = j * n + i;
            if src.mode == 6u {
                v_field[idx] *= exp(-w * damp_rate);
            } else {
                v_field[idx] = clamp(v_field[idx] + impulse.y * w, -12.0, 12.0);
            }
        }
    }
}

@compute @workgroup_size(16, 16)
fn apply_tracer_sources(@builtin(global_invocation_id) gid: vec3<u32>) {
    if src.mode != 1u && src.mode != 2u {
        return;
    }
    let tn = params.tracer_n;
    if gid.x >= tn || gid.y >= tn {
        return;
    }

    let tdx = 1.0 / f32(tn);
    let p = vec2<f32>((f32(gid.x) + 0.5) * tdx, (f32(gid.y) + 0.5) * tdx);
    let r = max(src.radius_uv, tdx);
    let d = segment_dist(p, src.prev_uv, src.pos_uv);
    if d >= r * 2.5 {
        return;
    }

    let w = exp(-d * d / (r * r * 0.45));
    let idx = gid.y * tn + gid.x;
    let cur = tr_load(idx);

    if src.mode == 1u {
        // Rate-limited OKLab premultiplied smoke injection with local saturation cap.
        let max_smoke = 1.5;
        let raw_add = src.strength * w * src.dt * 28.0;
        let total = cur.w + raw_add;
        if total > 1e-6 {
            let new_smoke = min(max_smoke, total);
            let blended_pre = (cur.xyz + src.color_oklab * raw_add) * (new_smoke / total);
            tr_store(idx, vec4<f32>(blended_pre, new_smoke));
        }
    } else if src.mode == 2u {
        let keep = clamp(1.0 - w * src.dt * 20.0, 0.0, 1.0);
        let next = cur * keep;
        tr_store(idx, select(vec4<f32>(0.0), next, next.w > 1e-5));
    }
}

@compute @workgroup_size(16, 16)
fn apply_temp_sources(@builtin(global_invocation_id) gid: vec3<u32>) {
    if src.mode != 4u && src.mode != 5u && src.mode != 7u && src.mode != 8u {
        return;
    }
    let n = params.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }

    let dx = 1.0 / f32(n);
    let p = vec2<f32>((f32(gid.x) + 0.5) * dx, (f32(gid.y) + 0.5) * dx);
    let r = max(src.radius_uv, dx);
    let d = segment_dist(p, src.prev_uv, src.pos_uv);
    if d >= r * 2.5 {
        return;
    }

    let w = exp(-d * d / (r * r * 0.45));
    let idx = gid.y * n + gid.x;
    var cell = temp_field[idx];
    if src.mode == 4u || src.mode == 5u {
        if src.mode == 4u {
            // Heat brush: gentle swipe makes a warm plume; holding can heat above 300 °C ignition (~80 -> 420 °C).
            let delta_t = src.strength * w * src.dt * 42.0;
            cell.x = clamp(cell.x + delta_t, -40.0, min(params.temp_max, 84.0));
        } else {
            // Cool brush: cools down to -100 °C (-24 T_sim) without hitting absolute zero.
            let delta_t = src.strength * w * src.dt * 28.0;
            cell.x = clamp(cell.x - delta_t, -24.0, params.temp_max);
        }
    } else if src.mode == 7u {
        let add_f = src.strength * w * src.dt * 26.0;
        cell.y = min(params.fuel_max, cell.y + add_f);
    } else if src.mode == 8u {
        // Spark / ignite: rapidly heat to ~720 °C (140 T_sim), reliably igniting fuel above 300 °C.
        let spark_t = mix(cell.x, 140.0, clamp(w * 0.94, 0.0, 1.0));
        cell.x = max(cell.x, spark_t);
    }
    temp_field[idx] = cell;
}
