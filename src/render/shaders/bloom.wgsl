struct BloomParams {
    texel_size: vec2<f32>,
    threshold: f32,
    knee: f32,
};

@group(0) @binding(0) var<uniform> params: BloomParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    // Map clip space (-1..1, +y up) to texture UV (0..1, +y down)
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

fn soft_threshold(col: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
    let br = max(col.r, max(col.g, col.b));
    let k = max(knee, 1e-4);
    let soft = clamp(br - threshold + k, 0.0, 2.0 * k);
    let soft_contrib = (soft * soft) / (4.0 * k);
    let contrib = max(soft_contrib, br - threshold) / max(br, 1e-5);
    return col * max(contrib, 0.0);
}

// 13-tap Jimenez downsample filter (Call of Duty: Advanced Warfare)
fn downsample_13(uv: vec2<f32>, ts: vec2<f32>) -> vec3<f32> {
    let a = textureSample(src_tex, src_sampler, uv + ts * vec2<f32>(-2.0, -2.0)).rgb;
    let b = textureSample(src_tex, src_sampler, uv + ts * vec2<f32>( 0.0, -2.0)).rgb;
    let c = textureSample(src_tex, src_sampler, uv + ts * vec2<f32>( 2.0, -2.0)).rgb;

    let d = textureSample(src_tex, src_sampler, uv + ts * vec2<f32>(-1.0, -1.0)).rgb;
    let e = textureSample(src_tex, src_sampler, uv + ts * vec2<f32>( 1.0, -1.0)).rgb;

    let f = textureSample(src_tex, src_sampler, uv + ts * vec2<f32>(-2.0,  0.0)).rgb;
    let g = textureSample(src_tex, src_sampler, uv).rgb;
    let h = textureSample(src_tex, src_sampler, uv + ts * vec2<f32>( 2.0,  0.0)).rgb;

    let i = textureSample(src_tex, src_sampler, uv + ts * vec2<f32>(-1.0,  1.0)).rgb;
    let j = textureSample(src_tex, src_sampler, uv + ts * vec2<f32>( 1.0,  1.0)).rgb;

    let k = textureSample(src_tex, src_sampler, uv + ts * vec2<f32>(-2.0,  2.0)).rgb;
    let l = textureSample(src_tex, src_sampler, uv + ts * vec2<f32>( 0.0,  2.0)).rgb;
    let m = textureSample(src_tex, src_sampler, uv + ts * vec2<f32>( 2.0,  2.0)).rgb;

    var res = g * 0.125;
    res += (a + c + k + m) * 0.03125;
    res += (b + f + h + l) * 0.0625;
    res += (d + e + i + j) * 0.125;
    return max(res, vec3<f32>(0.0));
}

@fragment
fn fs_prefilter(in: VsOut) -> @location(0) vec4<f32> {
    let sampled = downsample_13(in.uv, params.texel_size);
    let filtered = soft_threshold(sampled, params.threshold, params.knee);
    return vec4<f32>(filtered, 1.0);
}

@fragment
fn fs_downsample(in: VsOut) -> @location(0) vec4<f32> {
    let sampled = downsample_13(in.uv, params.texel_size);
    return vec4<f32>(sampled, 1.0);
}

// 9-tap tent filter upsample (blended additively onto next finer mip)
@fragment
fn fs_upsample(in: VsOut) -> @location(0) vec4<f32> {
    let ts = params.texel_size;
    let a = textureSample(src_tex, src_sampler, in.uv + ts * vec2<f32>(-1.0, -1.0)).rgb;
    let b = textureSample(src_tex, src_sampler, in.uv + ts * vec2<f32>( 0.0, -1.0)).rgb;
    let c = textureSample(src_tex, src_sampler, in.uv + ts * vec2<f32>( 1.0, -1.0)).rgb;

    let d = textureSample(src_tex, src_sampler, in.uv + ts * vec2<f32>(-1.0,  0.0)).rgb;
    let e = textureSample(src_tex, src_sampler, in.uv).rgb;
    let f = textureSample(src_tex, src_sampler, in.uv + ts * vec2<f32>( 1.0,  0.0)).rgb;

    let g = textureSample(src_tex, src_sampler, in.uv + ts * vec2<f32>(-1.0,  1.0)).rgb;
    let h = textureSample(src_tex, src_sampler, in.uv + ts * vec2<f32>( 0.0,  1.0)).rgb;
    let i = textureSample(src_tex, src_sampler, in.uv + ts * vec2<f32>( 1.0,  1.0)).rgb;

    let tent = (e * 4.0 + (b + d + f + h) * 2.0 + (a + c + g + i)) * (1.0 / 16.0);
    return vec4<f32>(max(tent, vec3<f32>(0.0)), 1.0);
}
