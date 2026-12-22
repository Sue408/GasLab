struct PanelUniform {
    rect_px: vec4<f32>,      // x, y, w, h in physical pixels
    surface_size: vec2<f32>, // surface width, height in physical pixels
    corner_radius_px: f32,
    view_mode: u32,          // 0=Tracer, 1=Velocity, 2=Pressure, 3=Vorticity, 4=Temperature
    pointer_uv: vec2<f32>,   // [0,1]^2 in sim domain, negative when outside
    brush_radius_uv: f32,
    time_sec: f32,
    accent_rgb: vec3<f32>,
    flags: u32,              // bit0=LMB, bit1=RMB, bit2=is_main
};

@group(0) @binding(0)
var<uniform> panel: PanelUniform;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

fn rounded_box_sdf(p: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let q = abs(p) - (half_size - vec2<f32>(radius));
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
}

fn swirl_pattern(uv: vec2<f32>, t: f32) -> vec2<f32> {
    let p = uv - vec2<f32>(0.5, 0.5);
    let r = length(p);
    let a = atan2(p.y, p.x) + sin(r * 7.0 - t * 0.9) * 0.65;
    return vec2<f32>(cos(a), sin(a)) * exp(-r * 2.2);
}

fn eval_tracer(uv: vec2<f32>, t: f32) -> vec3<f32> {
    let bg = mix(vec3<f32>(0.028, 0.052, 0.082), vec3<f32>(0.012, 0.022, 0.036), uv.y);

    let c1 = vec2<f32>(0.36 + 0.09 * cos(t * 0.35), 0.54 + 0.08 * sin(t * 0.42));
    let c2 = vec2<f32>(0.64 + 0.08 * sin(t * 0.31), 0.42 + 0.09 * cos(t * 0.27));
    let c3 = vec2<f32>(0.52 + 0.07 * cos(t * 0.47 + 1.4), 0.62 + 0.06 * sin(t * 0.38));

    let g1 = exp(-dot(uv - c1, uv - c1) * 14.0);
    let g2 = exp(-dot(uv - c2, uv - c2) * 16.0);
    let g3 = exp(-dot(uv - c3, uv - c3) * 18.0);

    var col = bg;
    col += vec3<f32>(0.384, 0.918, 0.827) * g1 * 0.42;
    col += vec3<f32>(0.965, 0.741, 0.310) * g2 * 0.36;
    col += vec3<f32>(0.984, 0.443, 0.522) * g3 * 0.30;

    // Subtle observation grid
    let grid = abs(fract(uv * 16.0 - 0.5) - 0.5) / 0.5;
    let line = 1.0 - smoothstep(0.0, 0.045, min(grid.x, grid.y));
    col += vec3<f32>(0.45, 0.62, 0.74) * line * 0.035;
    return col;
}

fn eval_velocity(uv: vec2<f32>, t: f32) -> vec3<f32> {
    let v = swirl_pattern(uv, t);
    let speed = clamp(length(v) * 1.45, 0.0, 1.0);
    let low = mix(vec3<f32>(0.03, 0.04, 0.07), vec3<f32>(0.85, 0.16, 0.20), clamp(speed * 1.7, 0.0, 1.0));
    return mix(low, vec3<f32>(0.98, 0.86, 0.28), smoothstep(0.45, 1.0, speed));
}

fn eval_pressure(uv: vec2<f32>, t: f32) -> vec3<f32> {
    let d1 = length(uv - vec2<f32>(0.42 + 0.06 * sin(t * 0.4), 0.55));
    let d2 = length(uv - vec2<f32>(0.64 - 0.05 * cos(t * 0.35), 0.40));
    let p = exp(-d2 * d2 * 18.0) - exp(-d1 * d1 * 18.0);
    let neg = vec3<f32>(0.24, 0.62, 0.96);
    let mid = vec3<f32>(0.04, 0.06, 0.09);
    let pos = vec3<f32>(0.95, 0.32, 0.42);
    if p < 0.0 {
        return mix(mid, neg, clamp(-p * 1.3, 0.0, 1.0));
    }
    return mix(mid, pos, clamp(p * 1.3, 0.0, 1.0));
}

fn eval_vorticity(uv: vec2<f32>, t: f32) -> vec3<f32> {
    let p = uv - vec2<f32>(0.5, 0.5);
    let w = sin(p.x * 11.0 + t * 0.5) * cos(p.y * 11.0 - t * 0.4) * exp(-dot(p, p) * 6.5);
    let neg = vec3<f32>(0.62, 0.35, 0.92);
    let mid = vec3<f32>(0.04, 0.05, 0.08);
    let pos = vec3<f32>(0.96, 0.78, 0.26);
    if w < 0.0 {
        return mix(mid, neg, clamp(-w * 1.8, 0.0, 1.0));
    }
    return mix(mid, pos, clamp(w * 1.8, 0.0, 1.0));
}

fn eval_temperature(uv: vec2<f32>, t: f32) -> vec3<f32> {
    let hot = exp(-dot(uv - vec2<f32>(0.62, 0.38 + 0.04 * sin(t * 0.5)), uv - vec2<f32>(0.62, 0.38 + 0.04 * sin(t * 0.5))) * 15.0);
    let cold = exp(-dot(uv - vec2<f32>(0.38, 0.64 - 0.04 * cos(t * 0.5)), uv - vec2<f32>(0.38, 0.64 - 0.04 * cos(t * 0.5))) * 15.0);
    let temp = hot - cold;
    let mid = vec3<f32>(0.04, 0.06, 0.09);
    if temp < 0.0 {
        return mix(mid, vec3<f32>(0.35, 0.78, 0.98), clamp(-temp * 1.3, 0.0, 1.0));
    }
    return mix(mid, vec3<f32>(0.98, 0.42, 0.48), clamp(temp * 1.3, 0.0, 1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let local_px = in.pos.xy - panel.rect_px.xy;
    let size_px = max(panel.rect_px.zw, vec2<f32>(1.0));
    let half_size = size_px * 0.5;
    let p_centered = local_px - half_size;
    let sdf = rounded_box_sdf(p_centered, half_size, panel.corner_radius_px);
    let alpha = 1.0 - smoothstep(-0.75, 0.75, sdf);
    if alpha <= 0.001 {
        discard;
    }

    let uv = clamp(local_px / size_px, vec2<f32>(0.0), vec2<f32>(1.0));
    var color: vec3<f32>;
    switch panel.view_mode {
        case 0u: { color = eval_tracer(uv, panel.time_sec); }
        case 1u: { color = eval_velocity(uv, panel.time_sec); }
        case 2u: { color = eval_pressure(uv, panel.time_sec); }
        case 3u: { color = eval_vorticity(uv, panel.time_sec); }
        default: { color = eval_temperature(uv, panel.time_sec); }
    }

    // Interactive cursor ring in normalized [0, 1]^2 domain to validate coordinate mapping.
    if panel.pointer_uv.x >= 0.0 && panel.pointer_uv.y >= 0.0 {
        let dist = length(uv - panel.pointer_uv);
        let r = max(panel.brush_radius_uv, 0.012);
        let px_uv = 1.25 / max(size_px.x, 1.0);
        let ring = 1.0 - smoothstep(px_uv * 0.8, px_uv * 2.2, abs(dist - r));
        let pressed = (panel.flags & 3u) != 0u;
        let fill = exp(-dist * dist / max(r * r * 0.35, 1e-5)) * select(0.14, 0.42, pressed);
        let ring_color = select(panel.accent_rgb, vec3<f32>(0.95, 0.98, 1.0), pressed);
        color += ring_color * (fill + ring * 0.85);
    }

    // Subtle glass vignette + top highlight on main view
    let is_main = (panel.flags & 4u) != 0u;
    if is_main {
        let v_dist = length((uv - vec2<f32>(0.5)) * vec2<f32>(1.25, 1.25));
        color *= 1.0 - smoothstep(0.45, 1.05, v_dist) * 0.32;
        let sheen = exp(-dot(uv - vec2<f32>(0.22, 0.02), uv - vec2<f32>(0.22, 0.02)) * 4.5);
        color += vec3<f32>(0.08, 0.10, 0.12) * sheen;
    }

    // Crisp 1px inner border along the rounded rect edge
    let border = 1.0 - smoothstep(0.0, 1.35, abs(sdf + 0.75));
    color = mix(color, vec3<f32>(0.22, 0.28, 0.36), border * 0.55);

    return vec4<f32>(color, alpha);
}
