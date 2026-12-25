//! Optional f16 storage path for the passive visual tracer field plus conversion kernels.

use crate::fluid::fields::FluidBuffers;
use crate::fluid::pipelines::{
    buf_entry, make_bg, make_bgl, make_compute, make_pl, make_wgsl, storage_entry,
};

fn transform(src: &str, marker: &str, f16: bool, decls32: &str, decls16: &str) -> String {
    let mut out = String::new();
    if f16 {
        out.push_str("enable f16;\n");
    }
    out.push_str(&src.replace(marker, if f16 { decls16 } else { decls32 }));
    out
}

pub(crate) fn dye_shader(f16: bool) -> String {
    let src = include_str!("shaders/dye_bfecc.wgsl");
    let d32 = r#"@group(0) @binding(3) var<storage, read> tracer_in: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> tracer_hat: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> tracer_back: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> tracer_out: array<vec4<f32>>;
fn tr_in_load(i: u32) -> vec4<f32> { return tracer_in[i]; }
fn tr_hat_load(i: u32) -> vec4<f32> { return tracer_hat[i]; }
fn tr_hat_store(i: u32, v: vec4<f32>) { tracer_hat[i] = v; }
fn tr_back_load(i: u32) -> vec4<f32> { return tracer_back[i]; }
fn tr_back_store(i: u32, v: vec4<f32>) { tracer_back[i] = v; }
fn tr_out_store(i: u32, v: vec4<f32>) { tracer_out[i] = v; }"#;
    let d16 = r#"@group(0) @binding(3) var<storage, read> tracer_in: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> tracer_hat: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read_write> tracer_back: array<vec4<f16>>;
@group(0) @binding(6) var<storage, read_write> tracer_out: array<vec4<f16>>;
fn tr_in_load(i: u32) -> vec4<f32> { return vec4<f32>(tracer_in[i]); }
fn tr_hat_load(i: u32) -> vec4<f32> { return vec4<f32>(tracer_hat[i]); }
fn tr_hat_store(i: u32, v: vec4<f32>) { tracer_hat[i] = vec4<f16>(v); }
fn tr_back_load(i: u32) -> vec4<f32> { return vec4<f32>(tracer_back[i]); }
fn tr_back_store(i: u32, v: vec4<f32>) { tracer_back[i] = vec4<f16>(v); }
fn tr_out_store(i: u32, v: vec4<f32>) { tracer_out[i] = vec4<f16>(v); }"#;
    transform(src, "// __TRACER_DECLS__", f16, d32, d16)
}

pub(crate) fn sources_shader(f16: bool) -> String {
    let src = include_str!("shaders/sources.wgsl");
    let d32 = r#"@group(0) @binding(3) var<storage, read_write> tracer: array<vec4<f32>>;
fn tr_load(i: u32) -> vec4<f32> { return tracer[i]; }
fn tr_store(i: u32, v: vec4<f32>) { tracer[i] = v; }"#;
    let d16 = r#"@group(0) @binding(3) var<storage, read_write> tracer: array<vec4<f16>>;
fn tr_load(i: u32) -> vec4<f32> { return vec4<f32>(tracer[i]); }
fn tr_store(i: u32, v: vec4<f32>) { tracer[i] = vec4<f16>(v); }"#;
    transform(src, "// __TRACER_DECLS__", f16, d32, d16)
}

pub(crate) fn emitters_shader(f16: bool) -> String {
    let src = crate::fluid::emitter::inject_mod_wgsl(include_str!("shaders/emitters.wgsl"));
    let d32 = r#"@group(0) @binding(3) var<storage, read_write> tracer: array<vec4<f32>>;
fn tr_load(i: u32) -> vec4<f32> { return tracer[i]; }
fn tr_store(i: u32, v: vec4<f32>) { tracer[i] = v; }"#;
    let d16 = r#"@group(0) @binding(3) var<storage, read_write> tracer: array<vec4<f16>>;
fn tr_load(i: u32) -> vec4<f32> { return vec4<f32>(tracer[i]); }
fn tr_store(i: u32, v: vec4<f32>) { tracer[i] = vec4<f16>(v); }"#;
    transform(&src, "// __TRACER_DECLS__", f16, d32, d16)
}

pub(crate) fn solid_shader(f16: bool) -> String {
    let src = include_str!("shaders/solid.wgsl");
    let d32 = r#"@group(0) @binding(7) var<storage, read_write> tracer_field: array<vec4<f32>>;
fn tr_solid_store(i: u32, v: vec4<f32>) { tracer_field[i] = v; }"#;
    let d16 = r#"@group(0) @binding(7) var<storage, read_write> tracer_field: array<vec4<f16>>;
fn tr_solid_store(i: u32, v: vec4<f32>) { tracer_field[i] = vec4<f16>(v); }"#;
    let mut body = transform(src, "// __TRACER_DECLS__", f16, d32, d16);
    if f16 {
        body = body
            .strip_prefix(
                "enable f16;
",
            )
            .unwrap()
            .to_owned();
    }
    format!(
        "{}{}\n{}",
        if f16 { "enable f16;\n" } else { "" },
        crate::fluid::solid::SOLID_SDF_WGSL,
        body
    )
}

pub(crate) fn reduce_shader(f16: bool) -> String {
    let src = include_str!("shaders/reduce.wgsl");
    let d32 = r#"@group(1) @binding(0) var<storage, read> tracer: array<vec4<f32>>;
fn tr_reduce_smoke(i: u32) -> f32 { return tracer[i].w; }"#;
    let d16 = r#"@group(1) @binding(0) var<storage, read> tracer: array<vec4<f16>>;
fn tr_reduce_smoke(i: u32) -> f32 { return f32(tracer[i].w); }"#;
    transform(src, "// __TRACER_REDUCE_DECL__", f16, d32, d16)
}

pub(crate) fn radiance_bake_shader(f16: bool) -> String {
    let src = include_str!("../render/shaders/radiance_bake.wgsl");
    let d32 = r#"@group(1) @binding(2) var<storage, read> tracer_field: array<vec4<f32>>;
fn tr_gi_smoke(i: u32) -> f32 { return tracer_field[i].w; }"#;
    let d16 = r#"@group(1) @binding(2) var<storage, read> tracer_field: array<vec4<f16>>;
fn tr_gi_smoke(i: u32) -> f32 { return f32(tracer_field[i].w); }"#;
    transform(src, "// __TRACER_GI_DECL__", f16, d32, d16)
}

pub(crate) fn display_shader(f16: bool) -> String {
    let src = include_str!("../render/shaders/display.wgsl");
    let d32 = r#"@group(1) @binding(5) var<storage, read> tracer_field: array<vec4<f32>>;
fn tr_display_load(i: u32) -> vec4<f32> { return tracer_field[i]; }"#;
    let d16 = r#"@group(1) @binding(5) var<storage, read> tracer_field: array<vec4<f16>>;
fn tr_display_load(i: u32) -> vec4<f32> { return vec4<f32>(tracer_field[i]); }"#;
    let mut body = transform(src, "// __TRACER_DISPLAY_DECL__", f16, d32, d16);
    if f16 {
        body = body
            .strip_prefix(
                "enable f16;
",
            )
            .unwrap()
            .to_owned();
    }
    format!(
        "{}{}\n{}\n{}\n{}",
        if f16 { "enable f16;\n" } else { "" },
        crate::fluid::solid::SOLID_SDF_WGSL,
        crate::render::norm::inject_wgsl(include_str!("../render/shaders/display_colormaps.wgsl")),
        include_str!("../render/shaders/display_optics.wgsl"),
        body
    )
}

pub struct TracerF16Converter {
    to_f16: wgpu::ComputePipeline,
    to_f32: wgpu::ComputePipeline,
    to_f16_bgs: [wgpu::BindGroup; 2],
    to_f32_bgs: [wgpu::BindGroup; 2],
}

impl TracerF16Converter {
    pub fn new(device: &wgpu::Device, buffers: &FluidBuffers) -> Option<Self> {
        if !device.features().contains(wgpu::Features::SHADER_F16) {
            return None;
        }
        let bgl = make_bgl(
            device,
            "tracer-f16-convert-bgl",
            &[storage_entry(0, true), storage_entry(1, false)],
        );
        let pl = make_pl(device, "tracer-f16-convert-pl", &[Some(&bgl)]);
        let src16 = "enable f16;\n@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;\n@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f16>>;\n@compute @workgroup_size(256) fn convert(@builtin(global_invocation_id) gid: vec3<u32>) { let i = gid.x; if i >= arrayLength(&src) { return; } dst[i] = vec4<f16>(src[i]); }\n";
        let to16 = make_wgsl(device, "tracer-to-f16", src16);
        let to_f16 = make_compute(device, "tracer-to-f16-pipe", &pl, &to16, "convert");
        let to32_mod = "enable f16;\n@group(0) @binding(0) var<storage, read> src: array<vec4<f16>>;\n@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;\n@compute @workgroup_size(256) fn convert(@builtin(global_invocation_id) gid: vec3<u32>) { let i = gid.x; if i >= arrayLength(&src) { return; } dst[i] = vec4<f32>(src[i]); }\n";
        let to32_mod = make_wgsl(device, "tracer-to-f32", to32_mod);
        let to_f32 = make_compute(device, "tracer-to-f32-pipe", &pl, &to32_mod, "convert");
        let f32_pair = [&buffers.tracer.a, &buffers.tracer.b];
        let f16_pair = [&buffers.tracer_f16.a, &buffers.tracer_f16.b];
        let to_f16_bgs = std::array::from_fn(|ts| {
            make_bg(
                device,
                "tracer-to-f16-bg",
                &bgl,
                &[buf_entry(0, f32_pair[ts]), buf_entry(1, f16_pair[ts])],
            )
        });
        let to_f32_bgs = std::array::from_fn(|ts| {
            make_bg(
                device,
                "tracer-to-f32-bg",
                &bgl,
                &[buf_entry(0, f16_pair[ts]), buf_entry(1, f32_pair[ts])],
            )
        });
        Some(Self {
            to_f16,
            to_f32,
            to_f16_bgs,
            to_f32_bgs,
        })
    }

    pub fn encode<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        tracer_swap: usize,
        to_f16: bool,
        cells: u32,
    ) {
        if to_f16 {
            pass.set_pipeline(&self.to_f16);
            pass.set_bind_group(0, &self.to_f16_bgs[tracer_swap], &[]);
        } else {
            pass.set_pipeline(&self.to_f32);
            pass.set_bind_group(0, &self.to_f32_bgs[tracer_swap], &[]);
        }
        pass.dispatch_workgroups(cells.div_ceil(256), 1, 1);
    }
}
