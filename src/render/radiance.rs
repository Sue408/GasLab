use bytemuck::{Pod, Zeroable};

use crate::fluid::fields::FluidBuffers;
use crate::gpu::profiler::{
    RENDER_SLOT_GI_BAKE, RENDER_SLOT_GI_CASCADES, RENDER_SLOT_GI_RESOLVE, RENDER_SLOT_GI_SMOOTH,
    RenderTsWriter,
};

/// GI media grid edge length in texels; features thinner than `1 / MEDIA_DIM` are not resolved.
pub const MEDIA_DIM: u32 = 256;
const WORKGROUP: u32 = 8;

#[derive(Debug, Clone, Copy)]
pub struct GiFrameConfig {
    pub enabled: bool,
    pub chamber_light: f32,
    pub shadow_depth: f32,
    pub fire_gi: f32,
    pub vel_n: u32,
    pub tracer_n: u32,
    pub is_compressible: bool,
    pub use_f16: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct RadianceUniform {
    vel_n: u32,
    tracer_n: u32,
    flags: u32,
    _pad0: u32,
    chamber_light: f32,
    shadow_depth: f32,
    fire_gi: f32,
    media_size: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CascadeLevelUniform {
    level: u32,
    probe_count: u32,
    rays_per_axis: u32,
    steps: u32,
    t_start_px: f32,
    t_end_px: f32,
    is_top: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GiDisplayUniform {
    enabled: f32,
    chamber_light: f32,
    shadow_depth: f32,
    fire_gi: f32,
}

struct BakeF16 {
    pipeline: wgpu::ComputePipeline,
    bgs: [[wgpu::BindGroup; 2]; 2],
}

pub struct RadianceRenderer {
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    bake_bgl: wgpu::BindGroupLayout,
    bake_pipeline: wgpu::ComputePipeline,
    bake_bgs: [[wgpu::BindGroup; 2]; 2],
    bake_f16: Option<BakeF16>,
    cascade_pipeline: wgpu::ComputePipeline,
    resolve_pipeline: wgpu::ComputePipeline,
    smooth_pipeline: wgpu::ComputePipeline,
    _level_bufs: Vec<wgpu::Buffer>,
    cascade_bgs: [wgpu::BindGroup; 4],
    resolve_bg: wgpu::BindGroup,
    smooth_bg: wgpu::BindGroup,
    _media_tex: wgpu::Texture,
    media_view: wgpu::TextureView,
    _cascade_a: wgpu::Texture,
    _cascade_b: wgpu::Texture,
    _gi_tex: wgpu::Texture,
    display_uniform_buf: wgpu::Buffer,
    pub display_bgl: wgpu::BindGroupLayout,
    display_bg: wgpu::BindGroup,
}

fn create_rg16f_tex(device: &wgpu::Device, label: &str) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: MEDIA_DIM,
            height: MEDIA_DIM,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_static_uniform<T: Pod>(device: &wgpu::Device, label: &str, data: &T) -> wgpu::Buffer {
    let bytes = bytemuck::bytes_of(data);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: true,
    });
    buf.slice(..)
        .get_mapped_range_mut()
        .expect("mapped radiance static uniform")
        .copy_from_slice(bytes);
    buf.unmap();
    buf
}

fn build_bake_bgs(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &FluidBuffers,
    t_pair: [&wgpu::Buffer; 2],
    media_view: &wgpu::TextureView,
) -> [[wgpu::BindGroup; 2]; 2] {
    let temp_pair = [&buffers.temperature.a, &buffers.temperature.b];
    std::array::from_fn(|vs| {
        std::array::from_fn(|ts| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("radiance-bake-bg"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffers.solid_fraction.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: temp_pair[vs].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: t_pair[ts].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(media_view),
                    },
                ],
            })
        })
    })
}

impl RadianceRenderer {
    pub fn new(device: &wgpu::Device, buffers: &FluidBuffers) -> Self {
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radiance-uniform"),
            size: std::mem::size_of::<RadianceUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let display_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gi-display-uniform"),
            size: std::mem::size_of::<GiDisplayUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("radiance-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let (media_tex, media_view) = create_rg16f_tex(device, "radiance-media-tex");
        let (cascade_a, cascade_a_view) = create_rg16f_tex(device, "radiance-cascade-a");
        let (cascade_b, cascade_b_view) = create_rg16f_tex(device, "radiance-cascade-b");
        let (gi_tex, gi_view) = create_rg16f_tex(device, "radiance-gi-tex");

        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("radiance-uniform-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("radiance-uniform-bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let ro_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bake_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("radiance-bake-bgl"),
            entries: &[
                ro_storage(0),
                ro_storage(1),
                ro_storage(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let bake_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("radiance-bake-pl"),
            bind_group_layouts: &[Some(&uniform_bgl), Some(&bake_bgl)],
            immediate_size: 0,
        });
        let bake_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("radiance-bake-shader"),
            source: wgpu::ShaderSource::Wgsl(
                crate::fluid::tracer_f16::radiance_bake_shader(false).into(),
            ),
        });
        let bake_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("radiance-bake-pipeline"),
            layout: Some(&bake_pl),
            module: &bake_shader,
            entry_point: Some("cs_bake_media"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bake_bgs = build_bake_bgs(
            device,
            &bake_bgl,
            buffers,
            [&buffers.tracer.a, &buffers.tracer.b],
            &media_view,
        );

        let bake_f16 = if device.features().contains(wgpu::Features::SHADER_F16) {
            let shader16 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("radiance-bake-f16-shader"),
                source: wgpu::ShaderSource::Wgsl(
                    crate::fluid::tracer_f16::radiance_bake_shader(true).into(),
                ),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("radiance-bake-f16-pipeline"),
                layout: Some(&bake_pl),
                module: &shader16,
                entry_point: Some("cs_bake_media"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            let bgs = build_bake_bgs(
                device,
                &bake_bgl,
                buffers,
                [&buffers.tracer_f16.a, &buffers.tracer_f16.b],
                &media_view,
            );
            Some(BakeF16 { pipeline, bgs })
        } else {
            None
        };

        let cascade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("radiance-cascade-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let cascade_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("radiance-cascade-pl"),
            bind_group_layouts: &[Some(&uniform_bgl), Some(&cascade_bgl)],
            immediate_size: 0,
        });
        let rc_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("radiance-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/radiance.wgsl").into()),
        });
        let cascade_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("radiance-cascade-pipeline"),
            layout: Some(&cascade_pl),
            module: &rc_shader,
            entry_point: Some("cs_cascade"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let resolve_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("radiance-resolve-pipeline"),
            layout: Some(&cascade_pl),
            module: &rc_shader,
            entry_point: Some("cs_resolve_gi"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let smooth_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("radiance-smooth-pipeline"),
            layout: Some(&cascade_pl),
            module: &rc_shader,
            entry_point: Some("cs_smooth_gi"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // 4 cascades ordered from coarsest (level 3) to finest (level 0):
        //   step 0 (c=3): in=B (unused), out=A
        //   step 1 (c=2): in=A,          out=B
        //   step 2 (c=1): in=B,          out=A
        //   step 3 (c=0): in=A,          out=B
        //   resolve:      in=B,          out=gi_tex
        let specs = [
            CascadeLevelUniform {
                level: 3,
                probe_count: 16,
                rays_per_axis: 16,
                steps: 32,
                t_start_px: 52.5,
                t_end_px: 220.0,
                is_top: 1,
                _pad: 0,
            },
            CascadeLevelUniform {
                level: 2,
                probe_count: 32,
                rays_per_axis: 8,
                steps: 16,
                t_start_px: 12.5,
                t_end_px: 52.5,
                is_top: 0,
                _pad: 0,
            },
            CascadeLevelUniform {
                level: 1,
                probe_count: 64,
                rays_per_axis: 4,
                steps: 8,
                t_start_px: 2.5,
                t_end_px: 12.5,
                is_top: 0,
                _pad: 0,
            },
            CascadeLevelUniform {
                level: 0,
                probe_count: 128,
                rays_per_axis: 2,
                steps: 4,
                t_start_px: 0.0,
                t_end_px: 2.5,
                is_top: 0,
                _pad: 0,
            },
        ];

        let level_bufs: Vec<wgpu::Buffer> = specs
            .iter()
            .enumerate()
            .map(|(i, s)| create_static_uniform(device, &format!("rc-level-{i}"), s))
            .collect();

        let make_cbg = |label: &str,
                        lbuf: &wgpu::Buffer,
                        prev_v: &wgpu::TextureView,
                        out_v: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &cascade_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: lbuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&media_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(prev_v),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(out_v),
                    },
                ],
            })
        };

        let cascade_bgs = [
            make_cbg("rc-bg-c3", &level_bufs[0], &cascade_b_view, &cascade_a_view),
            make_cbg("rc-bg-c2", &level_bufs[1], &cascade_a_view, &cascade_b_view),
            make_cbg("rc-bg-c1", &level_bufs[2], &cascade_b_view, &cascade_a_view),
            make_cbg("rc-bg-c0", &level_bufs[3], &cascade_a_view, &cascade_b_view),
        ];
        // Reuse cascade_a as raw GI scratch before 5x5 Gaussian smoothing into gi_tex (zero extra VRAM)
        let resolve_bg = make_cbg(
            "rc-bg-resolve",
            &level_bufs[3],
            &cascade_b_view,
            &cascade_a_view,
        );
        let smooth_bg = make_cbg("rc-bg-smooth", &level_bufs[3], &cascade_a_view, &gi_view);

        let display_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gi-display-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let display_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gi-display-bg"),
            layout: &display_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&gi_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: display_uniform_buf.as_entire_binding(),
                },
            ],
        });

        Self {
            uniform_buf,
            uniform_bg,
            bake_bgl,
            bake_pipeline,
            bake_bgs,
            bake_f16,
            cascade_pipeline,
            resolve_pipeline,
            smooth_pipeline,
            _level_bufs: level_bufs,
            cascade_bgs,
            resolve_bg,
            smooth_bg,
            _media_tex: media_tex,
            media_view,
            _cascade_a: cascade_a,
            _cascade_b: cascade_b,
            _gi_tex: gi_tex,
            display_uniform_buf,
            display_bgl,
            display_bg,
        }
    }

    pub fn rebind_fields(&mut self, device: &wgpu::Device, buffers: &FluidBuffers) {
        self.bake_bgs = build_bake_bgs(
            device,
            &self.bake_bgl,
            buffers,
            [&buffers.tracer.a, &buffers.tracer.b],
            &self.media_view,
        );
        if let Some(f16_state) = &mut self.bake_f16 {
            f16_state.bgs = build_bake_bgs(
                device,
                &self.bake_bgl,
                buffers,
                [&buffers.tracer_f16.a, &buffers.tracer_f16.b],
                &self.media_view,
            );
        }
    }

    pub fn display_bind_group(&self) -> &wgpu::BindGroup {
        &self.display_bg
    }

    pub fn encode_update(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        cfg: Option<GiFrameConfig>,
        vel_swap: usize,
        tracer_swap: usize,
        ts: Option<RenderTsWriter<'_>>,
    ) {
        let Some(cfg) = cfg.filter(|c| c.enabled) else {
            let off = GiDisplayUniform {
                enabled: 0.0,
                chamber_light: 0.0,
                shadow_depth: 0.0,
                fire_gi: 0.0,
            };
            queue.write_buffer(&self.display_uniform_buf, 0, bytemuck::bytes_of(&off));
            return;
        };

        let u = RadianceUniform {
            vel_n: cfg.vel_n.max(1),
            tracer_n: cfg.tracer_n.max(1),
            flags: u32::from(cfg.is_compressible),
            _pad0: 0,
            chamber_light: cfg.chamber_light.clamp(0.0, 2.0),
            shadow_depth: cfg.shadow_depth.clamp(0.0, 1.0),
            fire_gi: cfg.fire_gi.clamp(0.0, 2.0),
            media_size: MEDIA_DIM as f32,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));

        let disp = GiDisplayUniform {
            enabled: 1.0,
            chamber_light: u.chamber_light,
            shadow_depth: u.shadow_depth,
            fire_gi: u.fire_gi,
        };
        queue.write_buffer(&self.display_uniform_buf, 0, bytemuck::bytes_of(&disp));

        let wg = MEDIA_DIM / WORKGROUP;

        // Pass 1: bake optical media (emission.rgb, extinction)
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("radiance-bake-pass"),
                timestamp_writes: ts.map(|w| w.compute_writes(RENDER_SLOT_GI_BAKE)),
            });
            if cfg.use_f16
                && let Some(f16) = &self.bake_f16
            {
                pass.set_pipeline(&f16.pipeline);
                pass.set_bind_group(0, &self.uniform_bg, &[]);
                pass.set_bind_group(1, &f16.bgs[vel_swap][tracer_swap], &[]);
            } else {
                pass.set_pipeline(&self.bake_pipeline);
                pass.set_bind_group(0, &self.uniform_bg, &[]);
                pass.set_bind_group(1, &self.bake_bgs[vel_swap][tracer_swap], &[]);
            }
            pass.dispatch_workgroups(wg, wg, 1);
        }

        // Pass 2: 4-level Radiance Cascades (coarse c=3 -> fine c=0)
        for (level, bg) in self.cascade_bgs.iter().enumerate() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("radiance-cascade-pass"),
                timestamp_writes: ts
                    .map(|w| w.compute_writes(RENDER_SLOT_GI_CASCADES + level as u32)),
            });
            pass.set_pipeline(&self.cascade_pipeline);
            pass.set_bind_group(0, &self.uniform_bg, &[]);
            pass.set_bind_group(1, bg, &[]);
            pass.dispatch_workgroups(wg, wg, 1);
        }

        // Pass 3: resolve isotropic GI irradiance + jittered soft key-light transmittance
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("radiance-resolve-pass"),
                timestamp_writes: ts.map(|w| w.compute_writes(RENDER_SLOT_GI_RESOLVE)),
            });
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, &self.uniform_bg, &[]);
            pass.set_bind_group(1, &self.resolve_bg, &[]);
            pass.dispatch_workgroups(wg, wg, 1);
        }

        // Pass 4: 5x5 Gaussian filter eliminates residual IGN dither & shadow banding
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("radiance-smooth-pass"),
                timestamp_writes: ts.map(|w| w.compute_writes(RENDER_SLOT_GI_SMOOTH)),
            });
            pass.set_pipeline(&self.smooth_pipeline);
            pass.set_bind_group(0, &self.uniform_bg, &[]);
            pass.set_bind_group(1, &self.smooth_bg, &[]);
            pass.dispatch_workgroups(wg, wg, 1);
        }
    }
}
