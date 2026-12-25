use bytemuck::{Pod, Zeroable};

use crate::config::PivStyle;
use crate::fluid::fields::FluidBuffers;
use crate::gpu::profiler::{RENDER_SLOT_PIV_ADVECT, RENDER_SLOT_PIV_TRAIL, RenderTsWriter};
use crate::render::bloom::HDR_FORMAT;

pub const MAX_PIV_PARTICLES: u32 = 131_072;
/// PIV trail accumulation texture edge length in texels.
pub const TRAIL_RES: u32 = 1024;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ParticleGpu {
    pos: [f32; 2],
    vel: [f32; 2],
    prev_pos: [f32; 2],
    age: f32,
    life: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ParticleParams {
    vel_n: u32,
    count: u32,
    style: u32,
    flags: u32,
    dt: f32,
    inertia: f32,
    trail_decay: f32,
    max_speed: f32,
    time_sec: f32,
    frame_seed: u32,
    corner_radius_px: f32,
    age_dt: f32,
    rect_px: [f32; 4],
}

#[derive(Debug, Clone, Copy)]
pub struct PivFrameConfig {
    pub enabled: bool,
    pub count_k: u32,
    pub style: PivStyle,
    pub trail: f32,
    pub inertia: f32,
    pub dt: f32,
    pub age_dt: f32,
    pub max_speed: f32,
    pub time_sec: f32,
    pub vel_n: u32,
    pub paused: bool,
    pub is_light: bool,
    pub reset: bool,
    pub rect_px: [f32; 4],
    pub corner_radius_px: f32,
}

pub struct ParticleRenderer {
    params_buf: wgpu::Buffer,
    params_bg: wgpu::BindGroup,
    particle_buf: wgpu::Buffer,
    advect_pipe: wgpu::ComputePipeline,
    advect_bgl: wgpu::BindGroupLayout,
    advect_bgs: [wgpu::BindGroup; 2],
    fade_pipe: wgpu::RenderPipeline,
    draw_pipe: wgpu::RenderPipeline,
    draw_bg: wgpu::BindGroup,
    composite_pipe: wgpu::RenderPipeline,
    composite_bg: wgpu::BindGroup,
    _trail_tex: wgpu::Texture,
    trail_view: wgpu::TextureView,
    frame_counter: u32,
    needs_init: bool,
}

fn storage_entry(
    binding: u32,
    vis: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn build_advect_bgs(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &FluidBuffers,
    particle_buf: &wgpu::Buffer,
) -> [wgpu::BindGroup; 2] {
    let u_pair = [&buffers.u.a, &buffers.u.b];
    let v_pair = [&buffers.v.a, &buffers.v.b];
    std::array::from_fn(|vs| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("piv-advect-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_pair[vs].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: v_pair[vs].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buffers.solid_fraction.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: particle_buf.as_entire_binding(),
                },
            ],
        })
    })
}

impl ParticleRenderer {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        buffers: &FluidBuffers,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("piv-particles-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/particles.wgsl").into()),
        });

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("piv-params-buf"),
            size: std::mem::size_of::<ParticleParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let particle_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("piv-particle-buf"),
            size: (MAX_PIV_PARTICLES as usize * std::mem::size_of::<ParticleGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let params_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("piv-params-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE
                    | wgpu::ShaderStages::VERTEX
                    | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let params_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("piv-params-bg"),
            layout: &params_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            }],
        });

        let advect_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("piv-advect-bgl"),
            entries: &[
                storage_entry(0, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(1, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let advect_bgs = build_advect_bgs(device, &advect_bgl, buffers, &particle_buf);
        let advect_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("piv-advect-pl"),
            bind_group_layouts: &[Some(&params_bgl), Some(&advect_bgl)],
            immediate_size: 0,
        });
        let advect_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("piv-advect-pipe"),
            layout: Some(&advect_pl),
            module: &shader,
            entry_point: Some("cs_advect"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // Trail target (1024x1024 Rgba16Float)
        let trail_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("piv-trail-tex"),
            size: wgpu::Extent3d {
                width: TRAIL_RES,
                height: TRAIL_RES,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let trail_view = trail_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("piv-trail-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Multiplicative trail fade pipeline: dst = dst * src_alpha
        let fade_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("piv-fade-pl"),
            bind_group_layouts: &[Some(&params_bgl)],
            immediate_size: 0,
        });
        let fade_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("piv-fade-pipe"),
            layout: Some(&fade_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_fade"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::SrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::SrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Particle line-segment additive draw pipeline
        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("piv-draw-bgl"),
            entries: &[storage_entry(4, wgpu::ShaderStages::VERTEX, true)],
        });
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("piv-draw-bg"),
            layout: &draw_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 4,
                resource: particle_buf.as_entire_binding(),
            }],
        });
        let draw_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("piv-draw-pl"),
            bind_group_layouts: &[Some(&params_bgl), Some(&draw_bgl)],
            immediate_size: 0,
        });
        let draw_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("piv-draw-pipe"),
            layout: Some(&draw_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_particle"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_particle"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Main-viewport composite pipeline
        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("piv-comp-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("piv-comp-bg"),
            layout: &comp_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&trail_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("piv-comp-pl"),
            bind_group_layouts: &[Some(&params_bgl), Some(&comp_bgl)],
            immediate_size: 0,
        });
        let composite_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("piv-comp-pipe"),
            layout: Some(&comp_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_composite"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            params_buf,
            params_bg,
            particle_buf,
            advect_pipe,
            advect_bgl,
            advect_bgs,
            fade_pipe,
            draw_pipe,
            draw_bg,
            composite_pipe,
            composite_bg,
            _trail_tex: trail_tex,
            trail_view,
            frame_counter: 1,
            needs_init: true,
        }
    }

    pub fn rebind_fields(&mut self, device: &wgpu::Device, buffers: &FluidBuffers) {
        self.advect_bgs = build_advect_bgs(device, &self.advect_bgl, buffers, &self.particle_buf);
        self.needs_init = true;
    }

    pub fn request_reset(&mut self) {
        self.needs_init = true;
    }

    pub fn encode_update(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        cfg: PivFrameConfig,
        vel_swap: usize,
        ts: Option<RenderTsWriter<'_>>,
    ) {
        if !cfg.enabled {
            self.needs_init = true;
            return;
        }
        self.frame_counter = self.frame_counter.wrapping_add(1);
        let do_reset = self.needs_init || cfg.reset;
        self.needs_init = false;
        let count = (cfg.count_k * 1024).clamp(16_384, MAX_PIV_PARTICLES);
        // Map trail slider 0..1 to smooth multiplicative persistence 0.58..0.955
        let trail_decay = 0.58 + cfg.trail.clamp(0.0, 1.0).powf(0.65) * 0.375;
        let flags =
            u32::from(do_reset) | (u32::from(cfg.is_light) << 1) | (u32::from(cfg.paused) << 2);
        let uniform = ParticleParams {
            vel_n: cfg.vel_n,
            count,
            style: cfg.style.gpu_id(),
            flags,
            dt: cfg.dt.clamp(0.0, 0.05),
            inertia: cfg.inertia.clamp(0.0, 1.0),
            trail_decay,
            max_speed: cfg.max_speed.max(0.25),
            time_sec: cfg.time_sec,
            frame_seed: self
                .frame_counter
                .wrapping_mul(1_664_525)
                .wrapping_add(1013),
            corner_radius_px: cfg.corner_radius_px,
            age_dt: cfg.age_dt.clamp(0.0, 0.25),
            rect_px: cfg.rect_px,
        };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&uniform));

        // 1. Advect or reset particles on GPU
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("piv-advect-pass"),
                timestamp_writes: ts.map(|w| w.compute_writes(RENDER_SLOT_PIV_ADVECT)),
            });
            cpass.set_pipeline(&self.advect_pipe);
            cpass.set_bind_group(0, &self.params_bg, &[]);
            cpass.set_bind_group(1, &self.advect_bgs[vel_swap], &[]);
            cpass.dispatch_workgroups(count.div_ceil(256), 1, 1);
        }

        // 2. Fade & draw particle line trails into offscreen Rgba16Float trail texture
        if do_reset || !cfg.paused {
            let load_op = if do_reset {
                wgpu::LoadOp::Clear(wgpu::Color::BLACK)
            } else {
                wgpu::LoadOp::Load
            };
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("piv-trail-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.trail_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: load_op,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts.map(|w| w.render_writes(RENDER_SLOT_PIV_TRAIL)),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if !do_reset {
                rpass.set_pipeline(&self.fade_pipe);
                rpass.set_bind_group(0, &self.params_bg, &[]);
                rpass.draw(0..3, 0..1);
            }
            rpass.set_pipeline(&self.draw_pipe);
            rpass.set_bind_group(0, &self.params_bg, &[]);
            rpass.set_bind_group(1, &self.draw_bg, &[]);
            rpass.draw(0..(count * 2), 0..1);
        }
    }

    pub fn composite_main<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        rect_px: [f32; 4],
        surface_w: u32,
        surface_h: u32,
    ) {
        let x = (rect_px[0].floor().max(0.0) as u32).min(surface_w);
        let y = (rect_px[1].floor().max(0.0) as u32).min(surface_h);
        let w = (rect_px[2].ceil().max(0.0) as u32).min(surface_w.saturating_sub(x));
        let h = (rect_px[3].ceil().max(0.0) as u32).min(surface_h.saturating_sub(y));
        if w == 0 || h == 0 {
            return;
        }
        pass.set_scissor_rect(x, y, w, h);
        pass.set_pipeline(&self.composite_pipe);
        pass.set_bind_group(0, &self.params_bg, &[]);
        pass.set_bind_group(1, &self.composite_bg, &[]);
        pass.draw(0..3, 0..1);
        pass.set_scissor_rect(0, 0, surface_w, surface_h);
    }
}
