struct Particle {
    pos: vec2<f32>,
    vel: vec2<f32>,
    prev_pos: vec2<f32>,
    age: f32,
    life: f32,
};

struct ParticleParams {
    vel_n: u32,
    count: u32,
    style: u32,       // 0=Laser PIV, 1=Speed, 2=Spectral
    flags: u32,       // bit0=reset, bit1=is_light, bit2=paused
    dt: f32,
    inertia: f32,     // 0..1 Stokes relaxation inertia
    trail_decay: f32, // 0..0.97 per-frame multiplicative fade
    max_speed: f32,
    time_sec: f32,
    frame_seed: u32,
    corner_radius_px: f32,
    age_dt: f32,
    rect_px: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: ParticleParams;

// Compute bindings (4 storage buffers <= 8 WebGPU limit)
@group(1) @binding(0) var<storage, read> u_field: array<f32>;
@group(1) @binding(1) var<storage, read> v_field: array<f32>;
@group(1) @binding(2) var<storage, read> solid_fraction: array<f32>;
@group(1) @binding(3) var<storage, read_write> particles: array<Particle>;

// Particle draw binding (read-only storage in vertex shader)
@group(1) @binding(4) var<storage, read> particles_ro: array<Particle>;

// Composite bindings
@group(1) @binding(5) var trail_tex: texture_2d<f32>;
@group(1) @binding(6) var trail_sampler: sampler;

fn pcg_hash(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(seed: u32) -> f32 {
    return f32(pcg_hash(seed)) * (1.0 / 4294967296.0);
}

fn sample_vel(uv: vec2<f32>) -> vec2<f32> {
    let n = params.vel_n;
    let fn_ = f32(n);
    let ux = clamp(uv.x * fn_, 0.0, fn_);
    let uy = clamp(uv.y * fn_ - 0.5, 0.0, fn_ - 1.0);
    let ui0 = u32(floor(ux)); let uj0 = u32(floor(uy));
    let ui1 = min(ui0 + 1u, n); let uj1 = min(uj0 + 1u, n - 1u);
    let us = n + 1u;
    let u_val = mix(
        mix(u_field[uj0 * us + ui0], u_field[uj0 * us + ui1], ux - f32(ui0)),
        mix(u_field[uj1 * us + ui0], u_field[uj1 * us + ui1], ux - f32(ui0)),
        uy - f32(uj0),
    );

    let vx = clamp(uv.x * fn_ - 0.5, 0.0, fn_ - 1.0);
    let vy = clamp(uv.y * fn_, 0.0, fn_);
    let vi0 = u32(floor(vx)); let vj0 = u32(floor(vy));
    let vi1 = min(vi0 + 1u, n - 1u); let vj1 = min(vj0 + 1u, n);
    let v_val = mix(
        mix(v_field[vj0 * n + vi0], v_field[vj0 * n + vi1], vx - f32(vi0)),
        mix(v_field[vj1 * n + vi0], v_field[vj1 * n + vi1], vx - f32(vi0)),
        vy - f32(vj0),
    );
    return vec2<f32>(u_val, v_val);
}

fn sample_solid(uv: vec2<f32>) -> f32 {
    let n = params.vel_n;
    let fx = clamp(uv.x * f32(n) - 0.5, 0.0, f32(n - 1u));
    let fy = clamp(uv.y * f32(n) - 0.5, 0.0, f32(n - 1u));
    let i = u32(round(fx));
    let j = u32(round(fy));
    return solid_fraction[j * n + i];
}

fn respawn_particle(idx: u32, seed_base: u32, stagger_age: bool) -> Particle {
    var pos = vec2<f32>(0.5, 0.5);
    for (var attempt = 0u; attempt < 5u; attempt += 1u) {
        let s = seed_base ^ (idx * 1973u) ^ (attempt * 9277u);
        let cand = vec2<f32>(0.012 + rand01(s) * 0.976, 0.012 + rand01(s + 17u) * 0.976);
        pos = cand;
        if sample_solid(cand) < 0.35 {
            break;
        }
    }
    let life = 1.6 + rand01(seed_base ^ (idx * 3571u) ^ 101u) * 3.2;
    let age = select(0.0, rand01(seed_base ^ (idx * 6133u)) * life, stagger_age);
    let vel = sample_vel(pos);
    return Particle(pos, vel, pos, age, life);
}

@compute @workgroup_size(256)
fn cs_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= params.count {
        return;
    }
    let do_reset = (params.flags & 1u) != 0u;
    let paused = (params.flags & 4u) != 0u;
    if do_reset {
        particles[idx] = respawn_particle(idx, params.frame_seed + 7u, true);
        return;
    }
    if paused {
        return;
    }

    var p = particles[idx];
    if params.dt > 1e-6 {
        if p.life <= 0.01 || p.age >= p.life || p.pos.x <= 0.004 || p.pos.x >= 0.996 || p.pos.y <= 0.004 || p.pos.y >= 0.996 || sample_solid(p.pos) > 0.42 {
            particles[idx] = respawn_particle(idx, params.frame_seed, false);
            return;
        }

        let dt = params.dt;
        // RK2 midpoint fluid velocity evaluation
        let vf0 = sample_vel(p.pos);
        let mid = clamp(p.pos + vf0 * (0.5 * dt), vec2<f32>(0.002), vec2<f32>(0.998));
        let vf = sample_vel(mid);

        // Physical Stokes inertial relaxation: inertia > 0 throws heavy beads out of vortex cores
        var v_next = vf;
        if params.inertia > 0.005 {
            let tau = params.inertia * params.inertia * 0.34;
            let alpha = 1.0 - exp(-dt / max(tau, 1e-4));
            v_next = mix(p.vel, vf, alpha);
        }

        let next_pos = p.pos + v_next * dt;
        if next_pos.x <= 0.003 || next_pos.x >= 0.997 || next_pos.y <= 0.003 || next_pos.y >= 0.997 || sample_solid(next_pos) > 0.42 {
            particles[idx] = respawn_particle(idx, params.frame_seed + 31u, false);
            return;
        }

        p.prev_pos = p.pos;
        p.pos = next_pos;
        p.vel = v_next;
    }
    // Particle lifetime runs on wall-clock time so Supersonic acoustic substeps do not slow it down.
    p.age += params.age_dt;
    particles[idx] = p;
}

// --- Trail fade & composite full-screen triangle ---

struct FullVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FullVsOut {
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    var out: FullVsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@fragment
fn fs_fade() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, params.trail_decay);
}

// --- Particle line-segment trail rendering ---

struct ParticleVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

fn particle_color(vel: vec2<f32>, spd_norm: f32, style: u32) -> vec3<f32> {
    switch style {
        case 1u: {
            // Speed spectrum: deep cyan -> emerald -> bright gold -> white
            let c0 = mix(vec3<f32>(0.10, 0.45, 0.78), vec3<f32>(0.18, 0.88, 0.76), clamp(spd_norm * 2.0, 0.0, 1.0));
            let c1 = mix(c0, vec3<f32>(1.0, 0.82, 0.25), smoothstep(0.35, 0.85, spd_norm));
            return mix(c1, vec3<f32>(1.0, 0.98, 0.92), smoothstep(0.78, 1.0, spd_norm));
        }
        case 2u: {
            // Spectral directional fluorescence
            let a = atan2(vel.y, vel.x);
            let spec = vec3<f32>(0.55 + 0.45 * cos(a), 0.55 + 0.45 * cos(a - 2.094), 0.55 + 0.45 * cos(a - 4.188));
            return mix(spec * 0.75, spec * 1.25 + vec3<f32>(0.15), spd_norm);
        }
        default: {
            // 532nm Nd:YAG Laser PIV sheet (crisp mint-green to bright cyan-white core)
            return mix(vec3<f32>(0.22, 0.86, 0.62), vec3<f32>(0.78, 1.0, 0.92), clamp(spd_norm * 1.2, 0.0, 1.0));
        }
    }
}

@vertex
fn vs_particle(@builtin(vertex_index) vid: u32) -> ParticleVsOut {
    let idx = vid >> 1u;
    let is_head = (vid & 1u) == 1u;
    let p = particles_ro[idx];
    var out: ParticleVsOut;

    let d = p.pos - p.prev_pos;
    let dist = length(d);
    if p.life <= 0.01 || dist > 0.08 {
        out.pos = vec4<f32>(-2.0, -2.0, 0.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    var uv = select(p.prev_pos, p.pos, is_head);
    if dist < 0.0012 && !is_head {
        uv = p.pos - vec2<f32>(0.0012, 0.0);
    }
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let spd_norm = clamp(length(p.vel) / max(params.max_speed, 0.25), 0.0, 1.0);
    let life_t = clamp(p.age / max(p.life, 0.01), 0.0, 1.0);
    let life_fade = sin(life_t * 3.14159265);
    let end_fade = select(0.42, 1.0, is_head);
    let intensity = life_fade * end_fade * (0.28 + 0.72 * smoothstep(0.0, 0.25, spd_norm));
    let rgb = particle_color(p.vel, spd_norm, params.style) * (intensity * 0.65);

    out.pos = vec4<f32>(ndc, 0.0, 1.0);
    out.color = vec4<f32>(rgb, intensity);
    return out;
}

@fragment
fn fs_particle(in: ParticleVsOut) -> @location(0) vec4<f32> {
    return in.color;
}

// --- Composite trail texture onto main viewport with rounded corner clip ---

fn rounded_box_sdf(p: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let q = abs(p) - (half_size - vec2<f32>(radius));
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
}

@fragment
fn fs_composite(in: FullVsOut) -> @location(0) vec4<f32> {
    let local_px = in.pos.xy - params.rect_px.xy;
    let size_px = max(params.rect_px.zw, vec2<f32>(1.0));
    let half_size = size_px * 0.5;
    let sdf = rounded_box_sdf(local_px - half_size, half_size, params.corner_radius_px);
    let mask = 1.0 - smoothstep(-0.75, 0.75, sdf);
    if mask <= 0.001 {
        discard;
    }
    let uv = clamp(local_px / size_px, vec2<f32>(0.0), vec2<f32>(1.0));
    let raw = max(textureSampleLevel(trail_tex, trail_sampler, uv, 0.0).rgb, vec3<f32>(0.0));
    let luma = max(max(raw.r, raw.g), raw.b);
    if luma <= 0.002 {
        discard;
    }
    let is_light = (params.flags & 2u) != 0u;
    if is_light {
        // High-contrast dark ink PIV streaks on light paper optics
        let mapped = raw / (raw + vec3<f32>(0.75));
        let ink = clamp(vec3<f32>(0.08, 0.24, 0.34) * (1.0 - mapped * 0.35), vec3<f32>(0.02), vec3<f32>(0.35));
        let alpha = clamp(luma * 1.15, 0.0, 0.85) * mask;
        return vec4<f32>(ink, alpha);
    }
    // Filmic-compressed glowing laser trails on dark / soap-film chamber
    let glow = raw / (raw + vec3<f32>(0.85));
    let srgb = pow(clamp(glow * 1.35, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    let alpha = clamp(luma * 1.35, 0.0, 0.94) * mask;
    return vec4<f32>(srgb, alpha);
}
