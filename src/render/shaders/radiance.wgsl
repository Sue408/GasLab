// Pass 2, 3 & 4 of V4 2D Radiance Cascades Global Illumination + Cinema-Smooth Soft Shadows.
// 4 cascades (c = 3 -> 2 -> 1 -> 0) packed in 256x256 Rgba16Float ping-pong textures:
//   c=0: 128x128 probes, 2x2 rays (4 dirs),     interval [0.0, 2.5] px
//   c=1:  64x64  probes, 4x4 rays (16 dirs),    interval [2.5, 12.5] px
//   c=2:  32x32  probes, 8x8 rays (64 dirs),    interval [12.5, 52.5] px
//   c=3:  16x16  probes, 16x16 rays (256 dirs), interval [52.5, 220.0] px
// Followed by cs_resolve_gi (IGN-jittered fine-step area shadow) and cs_smooth_gi (5x5 Gaussian).

const TAU: f32 = 6.28318530718;

struct RadianceUniform {
    vel_n: u32,
    tracer_n: u32,
    flags: u32,
    _pad0: u32,
    chamber_light: f32,
    shadow_depth: f32,
    fire_gi: f32,
    media_size: f32,
};

struct CascadeLevelUniform {
    level: u32,
    probe_count: u32,
    rays_per_axis: u32,
    steps: u32,
    t_start_px: f32,
    t_end_px: f32,
    is_top: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> cfg: RadianceUniform;

@group(1) @binding(0) var<uniform> lvl: CascadeLevelUniform;
@group(1) @binding(1) var media_tex: texture_2d<f32>;
@group(1) @binding(2) var prev_cascade_tex: texture_2d<f32>;
@group(1) @binding(3) var linear_sampler: sampler;
@group(1) @binding(4) var out_tex: texture_storage_2d<rgba16float, write>;

// Interleaved Gradient Noise (Jorge Jimenez): high-frequency blue-like spatial dither
// that eliminates ray-marching staircase banding completely after a tiny 5x5 Gaussian pass.
fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Ambient sky/chamber boundary radiance when an outer ray exits the chamber cleanly.
fn chamber_boundary_sky(dir: vec2<f32>) -> vec3<f32> {
    let key_dir = normalize(vec2<f32>(-0.44, -0.90));
    let align = max(dot(dir, key_dir), 0.0);
    let top_lobe = pow(align, 3.0);
    let ambient = vec3<f32>(0.045, 0.068, 0.098);
    let key = vec3<f32>(0.45, 0.58, 0.72) * top_lobe;
    return (ambient + key) * cfg.chamber_light;
}

fn load_upper_ray(probe_coord: vec2<i32>, upper_probes: i32, upper_rpa: i32, ray_idx: i32) -> vec4<f32> {
    let pc = clamp(probe_coord, vec2<i32>(0), vec2<i32>(upper_probes - 1));
    let rx = ray_idx % upper_rpa;
    let ry = ray_idx / upper_rpa;
    let texel = pc * upper_rpa + vec2<i32>(rx, ry);
    return textureLoad(prev_cascade_tex, texel, 0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_cascade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = u32(cfg.media_size);
    if gid.x >= dim || gid.y >= dim {
        return;
    }

    let rpa = lvl.rays_per_axis;
    let probes = lvl.probe_count;
    let probe_xy = gid.xy / rpa;
    let ray_xy = gid.xy % rpa;
    let ray_idx = ray_xy.y * rpa + ray_xy.x;
    let total_rays = rpa * rpa;

    let probe_uv = (vec2<f32>(probe_xy) + vec2<f32>(0.5)) / f32(probes);
    let angle = (f32(ray_idx) + 0.5) * (TAU / f32(total_rays));
    let dir = vec2<f32>(cos(angle), sin(angle));

    let inv_dim = 1.0 / cfg.media_size;
    let t0 = lvl.t_start_px * inv_dim;
    let t1 = lvl.t_end_px * inv_dim;
    let dt = (t1 - t0) / f32(lvl.steps);
    let jitter = ign(vec2<f32>(gid.xy) + vec2<f32>(f32(lvl.level) * 17.0, 0.0));

    var rad = vec3<f32>(0.0);
    var trans = 1.0;
    var exited = false;

    for (var s = 0u; s < lvl.steps; s += 1u) {
        let dist = t0 + (f32(s) + jitter) * dt;
        let p = probe_uv + dir * dist;
        if p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 {
            exited = true;
            break;
        }
        let m = textureSampleLevel(media_tex, linear_sampler, p, 0.0);
        let ext = max(m.w, 0.0);
        let seg_tau = ext * dt;
        let seg_trans = exp(-seg_tau);
        let emit_w = select(dt, (1.0 - seg_trans) / max(ext, 1e-4), seg_tau > 1e-3);
        rad += trans * m.rgb * emit_w;
        trans *= seg_trans;
        if trans < 0.004 {
            trans = 0.0;
            break;
        }
    }

    if exited {
        rad += trans * chamber_boundary_sky(dir);
    } else if lvl.is_top != 0u {
        rad += trans * chamber_boundary_sky(dir) * 0.75;
    } else if trans > 0.004 {
        let upper_probes = i32(probes / 2u);
        let upper_rpa = i32(rpa * 2u);
        let up_f = (vec2<f32>(probe_xy) + vec2<f32>(0.5)) * 0.5 - vec2<f32>(0.5);
        let p00 = vec2<i32>(floor(up_f));
        let f = fract(up_f);
        let w00 = (1.0 - f.x) * (1.0 - f.y);
        let w10 = f.x * (1.0 - f.y);
        let w01 = (1.0 - f.x) * f.y;
        let w11 = f.x * f.y;

        var upper_sum = vec4<f32>(0.0);
        let base_r = i32(ray_idx * 4u);
        for (var k = 0; k < 4; k += 1) {
            let r = base_r + k;
            let s00 = load_upper_ray(p00, upper_probes, upper_rpa, r);
            let s10 = load_upper_ray(p00 + vec2<i32>(1, 0), upper_probes, upper_rpa, r);
            let s01 = load_upper_ray(p00 + vec2<i32>(0, 1), upper_probes, upper_rpa, r);
            let s11 = load_upper_ray(p00 + vec2<i32>(1, 1), upper_probes, upper_rpa, r);
            upper_sum += s00 * w00 + s10 * w10 + s01 * w01 + s11 * w11;
        }
        let upper = upper_sum * 0.25;
        rad += trans * upper.rgb;
        trans *= upper.a;
    }

    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(rad, trans));
}

fn probe0_irradiance(pc: vec2<i32>) -> vec3<f32> {
    let clamped = clamp(pc, vec2<i32>(0), vec2<i32>(127));
    let base = clamped * 2;
    let r0 = textureLoad(prev_cascade_tex, base + vec2<i32>(0, 0), 0).rgb;
    let r1 = textureLoad(prev_cascade_tex, base + vec2<i32>(1, 0), 0).rgb;
    let r2 = textureLoad(prev_cascade_tex, base + vec2<i32>(0, 1), 0).rgb;
    let r3 = textureLoad(prev_cascade_tex, base + vec2<i32>(1, 1), 0).rgb;
    return (r0 + r1 + r2 + r3) * 0.25;
}

// High-precision soft area-light shadow fan toward the upper-left chamber spotlight.
// Uses quadratic step growth (fine near obstacles, dense far out) + IGN phase & angle jitter
// so staircase banding and discrete ray ghosts are completely eliminated.
fn eval_soft_key_shadow(uv: vec2<f32>, pix: vec2<f32>) -> f32 {
    let base_angle = atan2(-0.88, -0.47);
    let cone_half = 0.24; // ~14 deg soft area-light penumbra half-angle
    let ray_count = 7;
    let steps = 48u;
    let max_dist = 0.92;
    let inv_steps = 1.0 / f32(steps);
    let j_ang = ign(pix) - 0.5;

    var vis_sum = 0.0;
    var w_sum = 0.0;
    for (var r = 0; r < ray_count; r += 1) {
        let u_r = ((f32(r) + 0.5 + j_ang * 0.85) / f32(ray_count)) * 2.0 - 1.0;
        let a = base_angle + u_r * cone_half;
        let dir = vec2<f32>(cos(a), sin(a));
        let w = exp(-1.8 * u_r * u_r);
        let j_step = ign(pix + vec2<f32>(f32(r) * 19.3, f32(r) * 7.1));

        var tr = 1.0;
        var prev_d = 0.0025; // start ~0.64 texel off surface to avoid self-acne
        for (var s = 0u; s < steps; s += 1u) {
            let t_norm = (f32(s) + 0.25 + 0.75 * j_step) * inv_steps;
            // Smooth fine-to-medium step distribution (sub-texel near obstacles, <0.028 far)
            let d = 0.0025 + max_dist * (0.35 * t_norm + 0.65 * t_norm * t_norm);
            let dt = max(d - prev_d, 0.001);
            prev_d = d;

            let p = uv + dir * d;
            if p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 {
                break;
            }
            let ext = max(textureSampleLevel(media_tex, linear_sampler, p, 0.0).w, 0.0);
            tr *= exp(-ext * dt * 0.95);
            if tr < 0.008 {
                tr = 0.0;
                break;
            }
        }
        vis_sum += tr * w;
        w_sum += w;
    }
    return clamp(vis_sum / max(w_sum, 1e-4), 0.0, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_resolve_gi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = u32(cfg.media_size);
    if gid.x >= dim || gid.y >= dim {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / cfg.media_size;

    let pf = uv * 128.0 - vec2<f32>(0.5);
    let p00 = vec2<i32>(floor(pf));
    let f = fract(pf);
    let c00 = probe0_irradiance(p00);
    let c10 = probe0_irradiance(p00 + vec2<i32>(1, 0));
    let c01 = probe0_irradiance(p00 + vec2<i32>(0, 1));
    let c11 = probe0_irradiance(p00 + vec2<i32>(1, 1));
    let gi_rgb = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);

    let key_vis = eval_soft_key_shadow(uv, vec2<f32>(gid.xy));
    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(gi_rgb, key_vis));
}

// Pass 4: 5x5 Gaussian smoothing on resolved GI & shadow transmittance
// melts any IGN dither & 256x256 pixelation into silky, continuous penumbra gradients.
@compute @workgroup_size(8, 8, 1)
fn cs_smooth_gi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = i32(cfg.media_size);
    let coord = vec2<i32>(gid.xy);
    if coord.x >= dim || coord.y >= dim {
        return;
    }

    let k = array<f32, 5>(0.06136, 0.24477, 0.38774, 0.24477, 0.06136);
    var acc = vec4<f32>(0.0);
    for (var dy = -2; dy <= 2; dy += 1) {
        let wy = k[dy + 2];
        for (var dx = -2; dx <= 2; dx += 1) {
            let p = clamp(coord + vec2<i32>(dx, dy), vec2<i32>(0), vec2<i32>(dim - 1));
            acc += textureLoad(prev_cascade_tex, p, 0) * (wy * k[dx + 2]);
        }
    }
    textureStore(out_tex, coord, acc);
}
