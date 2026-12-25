// Prepended at runtime with SOLID_SDF_WGSL (ShapeGpu, SolidUniform, shape_sdf).

@group(0) @binding(0) var<uniform> solid: SolidUniform;
@group(0) @binding(1) var<storage, read_write> solid_fraction: array<f32>;
@group(0) @binding(2) var<storage, read_write> u_field: array<f32>;
@group(0) @binding(3) var<storage, read_write> v_field: array<f32>;
@group(0) @binding(4) var<storage, read_write> p_field: array<f32>;
@group(0) @binding(5) var<storage, read_write> temp_field: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> omega_field: array<f32>;
// __TRACER_DECLS__

// Returns (target fraction, whether the nearest shape is a moving rigid body).
fn scene_target(p: vec2<f32>) -> vec2<f32> {
    var min_d = 1e6;
    var best_k = 64u;
    let count = min(solid.shape_count, 64u);
    for (var k = 0u; k < count; k += 1u) {
        let d = shape_sdf(p, solid.shapes[k]);
        if d < min_d {
            min_d = d;
            best_k = k;
        }
    }
    var moving = false;
    if best_k < count {
        let s = solid.shapes[best_k];
        // flags bits 1..2 hold SolidMotion (0=Fixed, 1=Pinned, 2=Free).
        moving = ((s.kind_flags.y >> 1u) & 3u) != 0u;
    }
    // Smooth 1-cell edge anti-aliasing for partial solid cells; deep interior reaches 1.0 cleanly.
    let half_band = 0.65 * solid.dx;
    let target_s = clamp(0.5 - min_d / max(2.0 * half_band, 1e-6), 0.0, 1.0);
    return vec2<f32>(target_s, select(0.0, 1.0, moving));
}

@compute @workgroup_size(16, 16)
fn advance_solid_fraction(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = solid.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }
    let idx = gid.y * n + gid.x;
    let p = vec2<f32>((f32(gid.x) + 0.5) * solid.dx, (f32(gid.y) + 0.5) * solid.dx);
    let tgt = scene_target(p);
    let cur = solid_fraction[idx];
    let max_step = solid.dt / max(solid.tau_land, 1e-4);
    // Rigid-body shapes track their SDF without landing lag; static shapes keep soft landing.
    let next = select(
        clamp(cur + clamp(tgt.x - cur, -max_step, max_step), 0.0, 1.0),
        tgt.x,
        tgt.y > 0.5,
    );
    solid_fraction[idx] = next;
}

fn moving_solid_target_vel(p: vec2<f32>) -> vec3<f32> {
    if solid.moving_flag == 0u {
        return vec3<f32>(0.0);
    }
    let count = min(solid.shape_count, 64u);
    let halo = 2.5 * solid.dx;
    var best_w = 0.0;
    var best_v = vec2<f32>(0.0);
    for (var k = 0u; k < count; k += 1u) {
        let s = solid.shapes[k];
        let v_lin = s.xform.zw;
        let omega = bitcast<f32>(s.kind_flags.z);
        if dot(v_lin, v_lin) < 1e-6 && abs(omega) < 1e-4 {
            continue;
        }
        let d = shape_sdf(p, s);
        if d < halo {
            let w = 1.0 - smoothstep(-solid.dx, halo, d);
            if w > best_w {
                best_w = w;
                let r = p - s.geom.xy;
                best_v = v_lin + vec2<f32>(-omega * r.y, omega * r.x);
            }
        }
    }
    return vec3<f32>(best_v, best_w);
}

@compute @workgroup_size(16, 16)
fn apply_solid_drag(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = solid.vel_n;
    let i = gid.x;
    let j = gid.y;
    let drag_rate = solid.dt / max(solid.tau_drag, 1e-5);

    // Interior vertical MAC faces u(i, j)
    if i > 0u && i < n && j < n {
        let s_l = solid_fraction[j * n + (i - 1u)];
        let s_r = solid_fraction[j * n + i];
        let s_face = 0.5 * (s_l + s_r);
        let idx = j * (n + 1u) + i;
        if s_l >= FULL_SOLID || s_r >= FULL_SOLID {
            u_field[idx] = 0.0;
        } else {
            let p = vec2<f32>(f32(i) * solid.dx, (f32(j) + 0.5) * solid.dx);
            let mv = moving_solid_target_vel(p);
            if mv.z > 1e-4 {
                let eff = max(s_face, mv.z * 0.45) * drag_rate;
                u_field[idx] = clamp((u_field[idx] + eff * mv.x) / (1.0 + eff), -12.0, 12.0);
            } else if s_face > 1e-5 {
                // Quadratic porosity keeps interior landing deceleration strong while avoiding
                // excessive 1-cell tangential braking on the fluid side of anti-aliased walls.
                u_field[idx] = u_field[idx] / (1.0 + (s_face * s_face) * drag_rate);
            }
        }
    }

    // Interior horizontal MAC faces v(i, j)
    if i < n && j > 0u && j < n {
        let s_u = solid_fraction[(j - 1u) * n + i];
        let s_d = solid_fraction[j * n + i];
        let s_face = 0.5 * (s_u + s_d);
        let idx = j * n + i;
        if s_u >= FULL_SOLID || s_d >= FULL_SOLID {
            v_field[idx] = 0.0;
        } else {
            let p = vec2<f32>((f32(i) + 0.5) * solid.dx, f32(j) * solid.dx);
            let mv = moving_solid_target_vel(p);
            if mv.z > 1e-4 {
                let eff = max(s_face, mv.z * 0.45) * drag_rate;
                v_field[idx] = clamp((v_field[idx] + eff * mv.y) / (1.0 + eff), -12.0, 12.0);
            } else if s_face > 1e-5 {
                v_field[idx] = v_field[idx] / (1.0 + (s_face * s_face) * drag_rate);
            }
        }
    }
}

@compute @workgroup_size(16, 16)
fn cleanup_inside_solid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = solid.vel_n;
    if gid.x >= n || gid.y >= n {
        return;
    }
    let idx = gid.y * n + gid.x;
    if solid_fraction[idx] >= FULL_SOLID {
        p_field[idx] = 0.0;
        temp_field[idx] = vec4<f32>(0.0);
        omega_field[idx] = 0.0;
    }
}

@compute @workgroup_size(16, 16)
fn cleanup_tracer_solid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tn = solid.tracer_n;
    if gid.x >= tn || gid.y >= tn {
        return;
    }
    let n = solid.vel_n;
    let u = (f32(gid.x) + 0.5) / f32(tn);
    let v = (f32(gid.y) + 0.5) / f32(tn);
    let sx = min(u32(floor(u * f32(n))), n - 1u);
    let sy = min(u32(floor(v * f32(n))), n - 1u);
    if solid_fraction[sy * n + sx] >= FULL_SOLID {
        tr_solid_store(gid.y * tn + gid.x, vec4<f32>(0.0));
    }
}
