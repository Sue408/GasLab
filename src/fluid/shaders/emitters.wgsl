struct EmitterGpu {
    pos_dir: vec4<f32>,        // cx, cy, dir_x, dir_y
    color_strength: vec4<f32>, // oklab_L, oklab_a, oklab_b, strength
    geom_kind: vec4<f32>,      // radius_uv, kind (1=nozzle, 2=fan, 3=heat, 4=cool), 0, 0
};

struct EmitterUniform {
    vel_n: u32,
    tracer_n: u32,
    dt: f32,
    count: u32,
    emitters: array<EmitterGpu, 32>,
};

@group(0) @binding(0) var<uniform> em: EmitterUniform;
@group(0) @binding(1) var<storage, read_write> u_field: array<f32>;
@group(0) @binding(2) var<storage, read_write> v_field: array<f32>;
@group(0) @binding(3) var<storage, read_write> tracer: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> temp_field: array<f32>;

@compute @workgroup_size(16, 16)
fn apply_emitter_vel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let count = min(em.count, 32u);
    if count == 0u {
        return;
    }
    let n = em.vel_n;
    let dx = 1.0 / f32(n);
    let i = gid.x;
    let j = gid.y;

    let do_u = i > 0u && i < n && j < n;
    let do_v = i < n && j > 0u && j < n;
    if !do_u && !do_v {
        return;
    }

    let pu = vec2<f32>(f32(i) * dx, (f32(j) + 0.5) * dx);
    let pv = vec2<f32>((f32(i) + 0.5) * dx, f32(j) * dx);
    var du = 0.0;
    var dv = 0.0;

    for (var k = 0u; k < count; k += 1u) {
        let e = em.emitters[k];
        let kind = u32(round(e.geom_kind.y));
        if kind != 1u && kind != 2u {
            continue;
        }
        let dir = e.pos_dir.zw;
        if dot(dir, dir) < 1e-4 {
            continue;
        }
        let r = max(e.geom_kind.x, dx);
        let inv_r2 = 1.0 / (r * r * 0.55);
        let cutoff = r * 2.5;
        let gain = select(28.0, 10.0, kind == 1u) * e.color_strength.w * em.dt;

        if do_u {
            let d = length(pu - e.pos_dir.xy);
            if d < cutoff {
                du += dir.x * gain * exp(-d * d * inv_r2);
            }
        }
        if do_v {
            let d = length(pv - e.pos_dir.xy);
            if d < cutoff {
                dv += dir.y * gain * exp(-d * d * inv_r2);
            }
        }
    }

    if do_u && du != 0.0 {
        let idx = j * (n + 1u) + i;
        u_field[idx] = clamp(u_field[idx] + du, -12.0, 12.0);
    }
    if do_v && dv != 0.0 {
        let idx = j * n + i;
        v_field[idx] = clamp(v_field[idx] + dv, -12.0, 12.0);
    }
}

@compute @workgroup_size(16, 16)
fn apply_emitter_tracer(@builtin(global_invocation_id) gid: vec3<u32>) {
    let count = min(em.count, 32u);
    let tn = em.tracer_n;
    if count == 0u || gid.x >= tn || gid.y >= tn {
        return;
    }

    let tdx = 1.0 / f32(tn);
    let p = vec2<f32>((f32(gid.x) + 0.5) * tdx, (f32(gid.y) + 0.5) * tdx);
    let idx = gid.y * tn + gid.x;
    var cur = tracer[idx];
    var touched = false;

    for (var k = 0u; k < count; k += 1u) {
        let e = em.emitters[k];
        if u32(round(e.geom_kind.y)) != 1u {
            continue;
        }
        let r = max(e.geom_kind.x, tdx);
        let d = length(p - e.pos_dir.xy);
        if d >= r * 2.5 {
            continue;
        }
        let w = exp(-d * d / (r * r * 0.45));
        let raw_add = e.color_strength.w * w * em.dt * 24.0;
        let total = cur.w + raw_add;
        if total > 1e-6 {
            let new_smoke = min(1.5, total);
            let blended_pre = (cur.xyz + e.color_strength.xyz * raw_add) * (new_smoke / total);
            cur = vec4<f32>(blended_pre, new_smoke);
            touched = true;
        }
    }

    if touched {
        tracer[idx] = cur;
    }
}

@compute @workgroup_size(16, 16)
fn apply_emitter_temp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let count = min(em.count, 32u);
    let n = em.vel_n;
    if count == 0u || gid.x >= n || gid.y >= n {
        return;
    }

    let dx = 1.0 / f32(n);
    let p = vec2<f32>((f32(gid.x) + 0.5) * dx, (f32(gid.y) + 0.5) * dx);
    var delta_t = 0.0;

    for (var k = 0u; k < count; k += 1u) {
        let e = em.emitters[k];
        let kind = u32(round(e.geom_kind.y));
        if kind != 3u && kind != 4u {
            continue;
        }
        let r = max(e.geom_kind.x, dx);
        let d = length(p - e.pos_dir.xy);
        if d >= r * 2.5 {
            continue;
        }
        let w = exp(-d * d / (r * r * 0.45));
        let sign = select(-1.0, 1.0, kind == 3u);
        delta_t += sign * e.color_strength.w * w * em.dt * 20.0;
    }

    if delta_t != 0.0 {
        let idx = gid.y * n + gid.x;
        temp_field[idx] = clamp(temp_field[idx] + delta_t, -5.0, 5.0);
    }
}
