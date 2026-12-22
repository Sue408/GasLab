struct PanelUniform {
    rect_px: vec4<f32>,      // x, y, w, h in physical pixels
    grid_dims: vec2<u32>,    // vel_n, tracer_n
    corner_radius_px: f32,
    view_mode: u32,          // 0=Tracer, 1=Velocity, 2=Pressure, 3=Vorticity, 4=Temperature
    pointer_uv: vec2<f32>,   // [0,1]^2 in sim domain, negative when outside
    brush_radius_uv: f32,
    time_sec: f32,
    accent_rgb: vec3<f32>,
    flags: u32,              // bit0=LMB, bit1=RMB, bit2=is_main
};

struct SimStats {
    max_speed: f32,
    max_pressure: f32,
    mean_p: f32,
    max_vort: f32,
    min_temp: f32,
    max_temp: f32,
    max_smoke: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> panel: PanelUniform;

@group(1) @binding(0) var<storage, read> u_field: array<f32>;
@group(1) @binding(1) var<storage, read> v_field: array<f32>;
@group(1) @binding(2) var<storage, read> p_field: array<f32>;
@group(1) @binding(3) var<storage, read> omega_field: array<f32>;
@group(1) @binding(4) var<storage, read> temp_field: array<f32>;
@group(1) @binding(5) var<storage, read> tracer_field: array<vec4<f32>>;
@group(1) @binding(6) var<storage, read> stats: SimStats;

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

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

fn oklab_to_linear_srgb(lab: vec3<f32>) -> vec3<f32> {
    let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    let s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    return vec3<f32>(
         4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    );
}

fn sample_vel(uv: vec2<f32>) -> vec2<f32> {
    let n = panel.grid_dims.x;
    let fn_ = f32(n);

    let ux = clamp(uv.x * fn_, 0.0, fn_);
    let uy = clamp(uv.y * fn_ - 0.5, 0.0, fn_ - 1.0);
    let ui0 = u32(floor(ux));
    let uj0 = u32(floor(uy));
    let ui1 = min(ui0 + 1u, n);
    let uj1 = min(uj0 + 1u, n - 1u);
    let utx = ux - f32(ui0);
    let uty = uy - f32(uj0);
    let u_stride = n + 1u;
    let u_val = mix(
        mix(u_field[uj0 * u_stride + ui0], u_field[uj0 * u_stride + ui1], utx),
        mix(u_field[uj1 * u_stride + ui0], u_field[uj1 * u_stride + ui1], utx),
        uty,
    );

    let vx = clamp(uv.x * fn_ - 0.5, 0.0, fn_ - 1.0);
    let vy = clamp(uv.y * fn_, 0.0, fn_);
    let vi0 = u32(floor(vx));
    let vj0 = u32(floor(vy));
    let vi1 = min(vi0 + 1u, n - 1u);
    let vj1 = min(vj0 + 1u, n);
    let vtx = vx - f32(vi0);
    let vty = vy - f32(vj0);
    let v_val = mix(
        mix(v_field[vj0 * n + vi0], v_field[vj0 * n + vi1], vtx),
        mix(v_field[vj1 * n + vi0], v_field[vj1 * n + vi1], vtx),
        vty,
    );

    return vec2<f32>(u_val, v_val);
}

fn sample_cell_p(uv: vec2<f32>) -> f32 {
    let n = panel.grid_dims.x;
    let fx = clamp(uv.x * f32(n) - 0.5, 0.0, f32(n - 1u));
    let fy = clamp(uv.y * f32(n) - 0.5, 0.0, f32(n - 1u));
    let i0 = u32(floor(fx));
    let j0 = u32(floor(fy));
    let i1 = min(i0 + 1u, n - 1u);
    let j1 = min(j0 + 1u, n - 1u);
    let tx = fx - f32(i0);
    let ty = fy - f32(j0);
    return mix(
        mix(p_field[j0 * n + i0], p_field[j0 * n + i1], tx),
        mix(p_field[j1 * n + i0], p_field[j1 * n + i1], tx),
        ty,
    );
}

fn sample_cell_omega(uv: vec2<f32>) -> f32 {
    let n = panel.grid_dims.x;
    let fx = clamp(uv.x * f32(n) - 0.5, 0.0, f32(n - 1u));
    let fy = clamp(uv.y * f32(n) - 0.5, 0.0, f32(n - 1u));
    let i0 = u32(floor(fx));
    let j0 = u32(floor(fy));
    let i1 = min(i0 + 1u, n - 1u);
    let j1 = min(j0 + 1u, n - 1u);
    let tx = fx - f32(i0);
    let ty = fy - f32(j0);
    return mix(
        mix(omega_field[j0 * n + i0], omega_field[j0 * n + i1], tx),
        mix(omega_field[j1 * n + i0], omega_field[j1 * n + i1], tx),
        ty,
    );
}

fn sample_cell_temp(uv: vec2<f32>) -> f32 {
    let n = panel.grid_dims.x;
    let fx = clamp(uv.x * f32(n) - 0.5, 0.0, f32(n - 1u));
    let fy = clamp(uv.y * f32(n) - 0.5, 0.0, f32(n - 1u));
    let i0 = u32(floor(fx));
    let j0 = u32(floor(fy));
    let i1 = min(i0 + 1u, n - 1u);
    let j1 = min(j0 + 1u, n - 1u);
    let tx = fx - f32(i0);
    let ty = fy - f32(j0);
    return mix(
        mix(temp_field[j0 * n + i0], temp_field[j0 * n + i1], tx),
        mix(temp_field[j1 * n + i0], temp_field[j1 * n + i1], tx),
        ty,
    );
}

fn sample_tracer(uv: vec2<f32>) -> vec4<f32> {
    let tn = panel.grid_dims.y;
    let fx = clamp(uv.x * f32(tn) - 0.5, 0.0, f32(tn - 1u));
    let fy = clamp(uv.y * f32(tn) - 0.5, 0.0, f32(tn - 1u));
    let i0 = u32(floor(fx));
    let j0 = u32(floor(fy));
    let i1 = min(i0 + 1u, tn - 1u);
    let j1 = min(j0 + 1u, tn - 1u);
    let tx = fx - f32(i0);
    let ty = fy - f32(j0);
    return mix(
        mix(tracer_field[j0 * tn + i0], tracer_field[j0 * tn + i1], tx),
        mix(tracer_field[j1 * tn + i0], tracer_field[j1 * tn + i1], tx),
        ty,
    );
}

fn eval_tracer(uv: vec2<f32>) -> vec3<f32> {
    var bg = mix(vec3<f32>(0.032, 0.056, 0.088), vec3<f32>(0.016, 0.026, 0.042), uv.y);
    let grid = abs(fract(uv * 16.0 - 0.5) - 0.5) / 0.5;
    let line = 1.0 - smoothstep(0.0, 0.045, min(grid.x, grid.y));
    bg += vec3<f32>(0.42, 0.56, 0.68) * line * 0.04;

    let tr = sample_tracer(uv);
    let smoke = max(tr.w, 0.0);
    if smoke < 1e-4 {
        return bg;
    }

    let inv_s = 1.0 / max(smoke, 1e-4);
    let lab = vec3<f32>(
        clamp(tr.x * inv_s, 0.0, 1.0),
        clamp(tr.y * inv_s, -0.40, 0.40),
        clamp(tr.z * inv_s, -0.40, 0.40),
    );
    let rgb_lin = clamp(oklab_to_linear_srgb(lab), vec3<f32>(0.0), vec3<f32>(1.0));
    let rgb_srgb = linear_to_srgb(rgb_lin);

    // Beer-Lambert thickness-to-opacity mapping
    let opacity = 1.0 - exp(-2.4 * smoke);
    return mix(bg, rgb_srgb, opacity);
}

fn eval_velocity(uv: vec2<f32>) -> vec3<f32> {
    let v = sample_vel(uv);
    let norm = max(stats.max_speed, 0.25);
    let speed = clamp(length(v) / norm, 0.0, 1.0);
    let low = mix(vec3<f32>(0.03, 0.04, 0.07), vec3<f32>(0.86, 0.17, 0.22), clamp(speed * 1.8, 0.0, 1.0));
    return mix(low, vec3<f32>(0.98, 0.88, 0.30), smoothstep(0.48, 1.0, speed));
}

fn eval_pressure(uv: vec2<f32>) -> vec3<f32> {
    let p = sample_cell_p(uv) - stats.mean_p;
    let norm = max(stats.max_pressure, 0.05);
    let v = clamp(p / norm, -1.0, 1.0);
    let mid = vec3<f32>(0.04, 0.06, 0.09);
    if v < 0.0 {
        return mix(mid, vec3<f32>(0.24, 0.64, 0.96), -v);
    }
    return mix(mid, vec3<f32>(0.96, 0.32, 0.42), v);
}

fn eval_vorticity(uv: vec2<f32>) -> vec3<f32> {
    let w = sample_cell_omega(uv);
    let norm = max(stats.max_vort, 1.0);
    let v = clamp(w / norm, -1.0, 1.0);
    let mid = vec3<f32>(0.04, 0.05, 0.08);
    if v < 0.0 {
        return mix(mid, vec3<f32>(0.64, 0.36, 0.94), -v);
    }
    return mix(mid, vec3<f32>(0.96, 0.78, 0.28), v);
}

fn eval_temperature(uv: vec2<f32>) -> vec3<f32> {
    let t = sample_cell_temp(uv);
    let norm = max(max(abs(stats.min_temp), abs(stats.max_temp)), 0.5);
    let v = clamp(t / norm, -1.0, 1.0);
    let mid = vec3<f32>(0.04, 0.06, 0.09);
    if v < 0.0 {
        return mix(mid, vec3<f32>(0.34, 0.78, 0.98), -v);
    }
    return mix(mid, vec3<f32>(0.98, 0.42, 0.48), v);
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
        case 0u: { color = eval_tracer(uv); }
        case 1u: { color = eval_velocity(uv); }
        case 2u: { color = eval_pressure(uv); }
        case 3u: { color = eval_vorticity(uv); }
        default: { color = eval_temperature(uv); }
    }

    if panel.pointer_uv.x >= 0.0 && panel.pointer_uv.y >= 0.0 {
        let dist = length(uv - panel.pointer_uv);
        let r = max(panel.brush_radius_uv, 0.012);
        let px_uv = 1.25 / max(size_px.x, 1.0);
        let ring = 1.0 - smoothstep(px_uv * 0.8, px_uv * 2.2, abs(dist - r));
        let pressed = (panel.flags & 3u) != 0u;
        let ring_color = select(panel.accent_rgb, vec3<f32>(0.95, 0.98, 1.0), pressed);
        color += ring_color * ring * select(0.55, 0.85, pressed);
    }

    let is_main = (panel.flags & 4u) != 0u;
    if is_main {
        let v_dist = length((uv - vec2<f32>(0.5)) * vec2<f32>(1.2, 1.2));
        color *= 1.0 - smoothstep(0.52, 1.08, v_dist) * 0.24;
    }

    let border = 1.0 - smoothstep(0.0, 1.25, abs(sdf + 0.75));
    color = mix(color, vec3<f32>(0.24, 0.30, 0.38), border * 0.38);

    return vec4<f32>(color, alpha);
}
