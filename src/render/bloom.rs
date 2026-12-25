use bytemuck::{Pod, Zeroable};

use crate::gpu::profiler::RenderTsWriter;

pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const BLOOM_MIPS: usize = 5;
const BLOOM_THRESHOLD: f32 = 0.24;
const BLOOM_KNEE: f32 = 0.22;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BloomParams {
    texel_size: [f32; 2],
    threshold: f32,
    knee: f32,
}

fn create_init_uniform(device: &wgpu::Device, label: &str, data: &BloomParams) -> wgpu::Buffer {
    let bytes = bytemuck::bytes_of(data);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: true,
    });
    buf.slice(..)
        .get_mapped_range_mut()
        .expect("mapped bloom uniform range")
        .copy_from_slice(bytes);
    buf.unmap();
    buf
}

fn create_hdr_tex(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

struct BloomTargets {
    width: u32,
    height: u32,
    _hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    _mip_texs: Vec<wgpu::Texture>,
    mip_views: Vec<wgpu::TextureView>,
    _down_params: Vec<wgpu::Buffer>,
    _up_params: Vec<wgpu::Buffer>,
    down_bgs: Vec<wgpu::BindGroup>,
    up_bgs: Vec<wgpu::BindGroup>,
    display_bg: wgpu::BindGroup,
}

/// HDR/Bloom render targets are capped at this edge length in pixels.
pub const MAX_HDR_DIM: u32 = 2048;

pub struct BloomPipeline {
    prefilter: wgpu::RenderPipeline,
    downsample: wgpu::RenderPipeline,
    upsample: wgpu::RenderPipeline,
    pass_bgl: wgpu::BindGroupLayout,
    pub display_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    _dummy_tex: wgpu::Texture,
    dummy_display_bg: wgpu::BindGroup,
    targets: Option<BloomTargets>,
    pending_size: Option<(u32, u32)>,
    cap_warned: bool,
    cap_requested: Option<(u32, u32)>,
}

impl BloomPipeline {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bloom-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/bloom.wgsl").into()),
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bloom-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let pass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom-pass-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let display_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom-display-bgl"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom-pl"),
            bind_group_layouts: &[Some(&pass_bgl)],
            immediate_size: 0,
        });

        let make_pipe = |label: &str, entry: &str, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };

        let prefilter = make_pipe("bloom-prefilter", "fs_prefilter", None);
        let downsample = make_pipe("bloom-downsample", "fs_downsample", None);
        let upsample = make_pipe("bloom-upsample", "fs_upsample", Some(additive));

        let (dummy_tex, dummy_view) = create_hdr_tex(device, "bloom-dummy-tex", 1, 1);
        let dummy_display_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom-dummy-display-bg"),
            layout: &display_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&dummy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&dummy_view),
                },
            ],
        });

        Self {
            prefilter,
            downsample,
            upsample,
            pass_bgl,
            display_bgl,
            sampler,
            _dummy_tex: dummy_tex,
            dummy_display_bg,
            targets: None,
            pending_size: None,
            cap_warned: false,
            cap_requested: None,
        }
    }

    pub fn cap_warning(&self) -> Option<(u32, u32)> {
        self.cap_requested
    }

    pub fn ensure_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let requested_w = width.max(32);
        let requested_h = height.max(32);
        let clamped = requested_w > MAX_HDR_DIM || requested_h > MAX_HDR_DIM;
        self.cap_requested = clamped.then_some((requested_w, requested_h));
        if clamped && !self.cap_warned {
            println!(
                "[GasLab] HDR/Bloom target capped at {MAX_HDR_DIM}x{MAX_HDR_DIM} (requested {}x{})",
                requested_w, requested_h
            );
            self.cap_warned = true;
        } else if !clamped {
            self.cap_warned = false;
        }
        let w = requested_w.min(MAX_HDR_DIM);
        let h = requested_h.min(MAX_HDR_DIM);
        if let Some(t) = &self.targets {
            if t.width == w && t.height == h {
                self.pending_size = None;
                return;
            }
            // Debounce drag-resize: rebuild only after the new size persists for a frame.
            if self.pending_size != Some((w, h)) {
                self.pending_size = Some((w, h));
                return;
            }
        }
        self.pending_size = None;

        let (hdr_tex, hdr_view) = create_hdr_tex(device, "tracer-hdr-tex", w, h);
        let mut mip_texs = Vec::with_capacity(BLOOM_MIPS);
        let mut mip_views = Vec::with_capacity(BLOOM_MIPS);
        let mut mip_sizes = Vec::with_capacity(BLOOM_MIPS);

        let mut mw = w;
        let mut mh = h;
        for _ in 0..BLOOM_MIPS {
            mw = (mw / 2).max(2);
            mh = (mh / 2).max(2);
            let (tex, view) = create_hdr_tex(device, "bloom-mip", mw, mh);
            mip_texs.push(tex);
            mip_views.push(view);
            mip_sizes.push((mw, mh));
        }

        let mut down_params = Vec::with_capacity(BLOOM_MIPS);
        let mut down_bgs = Vec::with_capacity(BLOOM_MIPS);
        for i in 0..BLOOM_MIPS {
            let (src_w, src_h, src_view) = if i == 0 {
                (w, h, &hdr_view)
            } else {
                (mip_sizes[i - 1].0, mip_sizes[i - 1].1, &mip_views[i - 1])
            };
            let p = create_init_uniform(
                device,
                "bloom-down-params",
                &BloomParams {
                    texel_size: [1.0 / src_w as f32, 1.0 / src_h as f32],
                    threshold: BLOOM_THRESHOLD,
                    knee: BLOOM_KNEE,
                },
            );
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom-down-bg"),
                layout: &self.pass_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: p.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            down_params.push(p);
            down_bgs.push(bg);
        }

        let mut up_params = Vec::with_capacity(BLOOM_MIPS - 1);
        let mut up_bgs = Vec::with_capacity(BLOOM_MIPS - 1);
        for i in (1..BLOOM_MIPS).rev() {
            let (src_w, src_h) = mip_sizes[i];
            let p = create_init_uniform(
                device,
                "bloom-up-params",
                &BloomParams {
                    texel_size: [1.2 / src_w as f32, 1.2 / src_h as f32],
                    threshold: 0.0,
                    knee: 0.0,
                },
            );
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom-up-bg"),
                layout: &self.pass_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: p.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&mip_views[i]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            up_params.push(p);
            up_bgs.push(bg);
        }

        let display_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom-display-bg"),
            layout: &self.display_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&mip_views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
            ],
        });

        self.targets = Some(BloomTargets {
            width: w,
            height: h,
            _hdr_tex: hdr_tex,
            hdr_view,
            _mip_texs: mip_texs,
            mip_views,
            _down_params: down_params,
            _up_params: up_params,
            down_bgs,
            up_bgs,
            display_bg,
        });
    }

    pub fn target_size(&self) -> Option<(u32, u32)> {
        self.targets.as_ref().map(|t| (t.width, t.height))
    }

    pub fn hdr_target(&self) -> Option<(&wgpu::TextureView, u32, u32)> {
        self.targets
            .as_ref()
            .map(|t| (&t.hdr_view, t.width, t.height))
    }

    pub fn display_bind_group(&self, enabled: bool) -> &wgpu::BindGroup {
        if enabled && let Some(t) = &self.targets {
            return &t.display_bg;
        }
        &self.dummy_display_bg
    }

    pub fn encode_mip_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ts: Option<RenderTsWriter<'_>>,
    ) {
        let Some(t) = &self.targets else {
            return;
        };

        // Downsample chain: hdr -> mip[0] (prefilter) -> mip[1..4] (slots 1..=5)
        for i in 0..BLOOM_MIPS {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom-downsample-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.mip_views[i],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts.map(|w| w.render_writes(1 + i as u32)),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(if i == 0 {
                &self.prefilter
            } else {
                &self.downsample
            });
            pass.set_bind_group(0, &t.down_bgs[i], &[]);
            pass.draw(0..3, 0..1);
        }

        // Additive upsample chain: mip[4] -> mip[3] -> ... -> mip[0] (slots 6..=9)
        for (idx, dst_mip) in (0..BLOOM_MIPS - 1).rev().enumerate() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom-upsample-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.mip_views[dst_mip],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts.map(|w| w.render_writes(6 + idx as u32)),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.upsample);
            pass.set_bind_group(0, &t.up_bgs[idx], &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
