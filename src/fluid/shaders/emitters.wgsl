// __EMITTER_MOD_CONSTS__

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

struct EmitterGpu {
    pos_dir: vec4<f32>,    // cx, cy, jet_vx, jet_vy (length = jet power 0..2.5)
    color_rate: vec4<f32>, // oklab_L, oklab_a, oklab_b, matter_rate (0..2.5)
    geom_heat: vec4<f32>,  // radius_uv, matter_kind (0=none,1=smoke,2=fuel), signed_heat (-3..+3), active
    mod_ctrl: vec4<f32>,   // mod_mode (0=const,1=one_shot,2=pulse,3=acoustic), freq, phase_turns, duty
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

@group(0) @binding(0) var<uniform> em: EmitterUniform;
@group(0) @binding(1) var<storage, read_write> u_field: array<f32>;
@group(0) @binding(2) var<storage, read_write> v_field: array<f32>;
// __TRACER_DECLS__
@group(0) @binding(4) var<storage, read_write> temp_field: array<vec4<f32>>;
@group(0) @binding(5) var<uniform> params: SimParams;

fn emitter_mod_gain(e: EmitterGpu) -> f32 {
    if e.geom_heat.w < 0.5 {
        return 0.0;
    }
    let mode = u32(round(max(e.mod_ctrl.x, 0.0)));
    if mode == 1u {
        let elapsed = em.sim_time - e.mod_extra.x;
        return select(0.0, 1.0, elapsed >= 0.0 && elapsed < em.one_shot_window);
    }
    if mode == 2u {
        let freq = emitter_mod_freq(e.mod_ctrl.y);
        let duty = emitter_mod_duty(e.mod_ctrl.w);
        return select(0.0, 1.0, fract(em.sim_time * freq + e.mod_ctrl.z) < duty);
    }
    if mode == 3u {
        if params.solver_mode != 1u {
            return 1.0;
        }
        let freq = emitter_mod_freq(e.mod_ctrl.y);
        return sin(6.2831853 * (em.sim_time * freq + e.mod_ctrl.z));
    }
    return 1.0;
}

// Target-bounded exponential relaxation toward jet velocity: high power stays fast yet never accumulates to infinity.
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
    var u_val = select(0.0, u_field[j * (n + 1u) + i], do_u);
    var v_val = select(0.0, v_field[j * n + i], do_v);
    var touched_u = false;
    var touched_v = false;

    for (var k = 0u; k < count; k += 1u) {
        let e = em.emitters[k];
        let gain = emitter_mod_gain(e);
        if abs(gain) < 1e-3 {
            continue;
        }
        let jvec = e.pos_dir.zw;
        let jpwr = length(jvec);
        if jpwr < 1e-4 {
            continue;
        }
        let target_v = jvec * (1.9 * gain); // jet_power 0..2.5 -> target speed 0..4.75 u/s
        let r = max(e.geom_heat.x, dx);
        let inv_r2 = 1.0 / (r * r * 0.55);
        let cutoff = r * 2.5;
        let relax_rate = 18.0 * em.dt;

        if do_u {
            let d = length(pu - e.pos_dir.xy);
            if d < cutoff {
                let w = exp(-d * d * inv_r2);
                let alpha = 1.0 - exp(-relax_rate * w);
                u_val = mix(u_val, target_v.x, alpha);
                touched_u = true;
            }
        }
        if do_v {
            let d = length(pv - e.pos_dir.xy);
            if d < cutoff {
                let w = exp(-d * d * inv_r2);
                let alpha = 1.0 - exp(-relax_rate * w);
                v_val = mix(v_val, target_v.y, alpha);
                touched_v = true;
            }
        }
    }

    if touched_u {
        u_field[j * (n + 1u) + i] = clamp(u_val, -12.0, 12.0);
    }
    if touched_v {
        v_field[j * n + i] = clamp(v_val, -12.0, 12.0);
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
    var cur = tr_load(idx);
    var touched = false;

    for (var k = 0u; k < count; k += 1u) {
        let e = em.emitters[k];
        let gain = emitter_mod_gain(e);
        if gain <= 1e-3 || u32(round(e.geom_heat.y)) != 1u || e.color_rate.w <= 1e-4 {
            continue;
        }
        let r = max(e.geom_heat.x, tdx);
        let d = length(p - e.pos_dir.xy);
        if d >= r * 2.5 {
            continue;
        }
        let w = exp(-d * d / (r * r * 0.45));
        let raw_add = e.color_rate.w * gain * w * em.dt * 24.0;
        let total = cur.w + raw_add;
        if total > 1e-6 {
            let new_smoke = min(1.5, total);
            let blended_pre = (cur.xyz + e.color_rate.xyz * raw_add) * (new_smoke / total);
            cur = vec4<f32>(blended_pre, new_smoke);
            touched = true;
        }
    }

    if touched {
        tr_store(idx, cur);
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
    let idx = gid.y * n + gid.x;
    var cell = temp_field[idx];
    var touched = false;

    for (var k = 0u; k < count; k += 1u) {
        let e = em.emitters[k];
        let gain = emitter_mod_gain(e);
        if gain <= 1e-3 {
            continue;
        }
        let matter_kind = u32(round(e.geom_heat.y));
        let heat = e.geom_heat.z;
        let has_fuel = matter_kind == 2u && e.color_rate.w > 1e-4;
        let has_heat = abs(heat) > 1e-4;
        if !has_fuel && !has_heat {
            continue;
        }
        let r = max(e.geom_heat.x, dx);
        let d = length(p - e.pos_dir.xy);
        if d >= r * 2.5 {
            continue;
        }
        let w = exp(-d * d / (r * r * 0.45));
        if has_fuel {
            cell.y = min(params.fuel_max, cell.y + e.color_rate.w * gain * w * em.dt * 24.0);
            touched = true;
        }
        if has_heat {
            // Target-bounded thermal relaxation:
            //   heat < 0: cooling emitter down to -100 °C (-24 T_sim)
            //   0 < heat <= 1.0: gentle heater / warm plume (below auto-ignition unless pushed higher)
            //   heat > 1.0: high-coupling pilot igniter / glow plug (550..1120 °C) so fast fuel streams
            //               ignite reliably in the flameholder wake while preserving high-speed blowout.
            let pilot = smoothstep(0.95, 1.45, heat);
            let target_t = select(
                clamp(heat * 55.0 + pilot * 65.0, 0.0, min(params.temp_max, 220.0)),
                clamp(heat * 5.0, -24.0, 0.0),
                heat < 0.0,
            );
            let rate = select(mix(22.0, 68.0, pilot), 20.0, heat < 0.0);
            let alpha = 1.0 - exp(-rate * gain * w * em.dt);
            if (heat > 0.0 && cell.x < target_t) || (heat < 0.0 && cell.x > target_t) {
                cell.x = mix(cell.x, target_t, alpha);
            }
            touched = true;
        }
    }

    if touched {
        temp_field[idx] = cell;
    }
}
