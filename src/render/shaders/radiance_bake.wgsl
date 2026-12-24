// Pass 1 of V4 2D Radiance Cascades: bakes fluid solid_fraction, temperature/fire emission,
// and smoke optical density into a 256x256 Rgba16Float optical media texture (emission.rgb, extinction).

struct RadianceUniform {
    vel_n: u32,
    tracer_n: u32,
    flags: u32,         // bit0=compressible, bit1=is_light
    _pad0: u32,
    chamber_light: f32,
    shadow_depth: f32,
    fire_gi: f32,
    media_size: f32,
};

@group(0) @binding(0) var<uniform> cfg: RadianceUniform;

@group(1) @binding(0) var<storage, read> solid_fraction: array<f32>;
@group(1) @binding(1) var<storage, read> temp_field: array<vec4<f32>>;
// __TRACER_GI_DECL__
@group(1) @binding(3) var media_out: texture_storage_2d<rgba16float, write>;

struct BilinearCell { idx00: u32, idx10: u32, idx01: u32, idx11: u32, tx: f32, ty: f32 };

fn bilinear_cell(uv: vec2<f32>, n: u32) -> BilinearCell {
    let fx = clamp(uv.x * f32(n) - 0.5, 0.0, f32(n - 1u));
    let fy = clamp(uv.y * f32(n) - 0.5, 0.0, f32(n - 1u));
    let i0 = u32(floor(fx));
    let j0 = u32(floor(fy));
    let i1 = min(i0 + 1u, n - 1u);
    let j1 = min(j0 + 1u, n - 1u);
    return BilinearCell(
        j0 * n + i0,
        j0 * n + i1,
        j1 * n + i0,
        j1 * n + i1,
        fx - f32(i0),
        fy - f32(j0),
    );
}

fn sample_solid(uv: vec2<f32>) -> f32 {
    let b = bilinear_cell(uv, cfg.vel_n);
    return mix(
        mix(solid_fraction[b.idx00], solid_fraction[b.idx10], b.tx),
        mix(solid_fraction[b.idx01], solid_fraction[b.idx11], b.tx),
        b.ty,
    );
}

fn sample_thermal(uv: vec2<f32>) -> vec4<f32> {
    let b = bilinear_cell(uv, cfg.vel_n);
    return mix(
        mix(temp_field[b.idx00], temp_field[b.idx10], b.tx),
        mix(temp_field[b.idx01], temp_field[b.idx11], b.tx),
        b.ty,
    );
}

fn sample_smoke(uv: vec2<f32>) -> f32 {
    let b = bilinear_cell(uv, cfg.tracer_n);
    return mix(
        mix(tr_gi_smoke(b.idx00), tr_gi_smoke(b.idx10), b.tx),
        mix(tr_gi_smoke(b.idx01), tr_gi_smoke(b.idx11), b.tx),
        b.ty,
    );
}

fn fire_emission_hdr(burn: f32) -> vec3<f32> {
    let f = clamp(burn * 0.55, 0.0, 1.6);
    let low = mix(vec3<f32>(1.15, 0.18, 0.02), vec3<f32>(2.40, 0.92, 0.09), clamp(f * 2.2, 0.0, 1.0));
    let mid = mix(low, vec3<f32>(3.30, 2.25, 0.50), smoothstep(0.35, 0.90, f));
    let hot = mix(mid, vec3<f32>(4.20, 3.80, 3.90), smoothstep(0.85, 1.50, f));
    return hot * smoothstep(0.015, 0.18, f);
}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_media(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = u32(cfg.media_size);
    if gid.x >= dim || gid.y >= dim {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / cfg.media_size;
    let solid = clamp(sample_solid(uv), 0.0, 1.0);
    let th = sample_thermal(uv);
    let smoke = max(sample_smoke(uv), 0.0);
    let is_comp = (cfg.flags & 1u) != 0u;

    // Optical extinction in UV-inverse units: solids are opaque walls, smoke attenuates smoothly.
    let solid_ext = smoothstep(0.10, 0.65, solid) * 140.0;
    let smoke_ext = smoke * (1.2 + 5.8 * cfg.shadow_depth);
    let extinction = max(solid_ext, smoke_ext);

    var emission = vec3<f32>(0.0);
    if solid < 0.55 {
        if is_comp {
            // Density-weighted supersonic combustion front + glowing Mach-diamond exhaust plume.
            let rho = max(1.0 + th.y, 0.03);
            let p_rel = rho * max(1.0 + th.x, 0.01);
            let rho_w = smoothstep(0.24, 0.95, rho);
            let burn = max(th.w, 0.0);
            if burn > 0.015 {
                let ch = vec3<f32>(0.35, 0.65, 1.60) * smoothstep(0.15, 1.5, burn);
                emission += (fire_emission_hdr(burn * 1.1) + ch) * (10.0 * smoothstep(0.15, 0.65, rho));
            }
            let hot_plume = smoothstep(1.15, 4.80, th.x);
            let p_boost = smoothstep(0.85, 2.50, p_rel);
            let plume_col = mix(
                vec3<f32>(0.35, 0.65, 1.65),
                vec3<f32>(2.90, 1.50, 0.45),
                smoothstep(0.15, 0.72, hot_plume * mix(0.4, 1.2, p_boost)),
            );
            emission += plume_col * (hot_plume * rho_w * mix(0.35, 1.35, p_boost) * 7.5);
        } else {
            if th.z > 0.015 {
                emission += fire_emission_hdr(th.z) * 16.0;
            }
            // Hot non-combusting thermal plumes above ~150 °C emit a soft amber-infrared glow
            let hot_plume = smoothstep(26.0, 140.0, th.x);
            emission += vec3<f32>(1.35, 0.45, 0.12) * (hot_plume * 2.4);
        }
    }

    textureStore(media_out, vec2<i32>(gid.xy), vec4<f32>(emission, extinction));
}
