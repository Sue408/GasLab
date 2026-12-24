use crate::fluid::fields::FluidBuffers;
use crate::render::bloom::HDR_FORMAT;

pub use uniform::{MAX_PANELS, PanelUniform, build_panel_uniforms};
mod uniform;

struct PanelF16 {
    pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    hdr_pipeline: wgpu::RenderPipeline,
    field_bgs: [[wgpu::BindGroup; 2]; 2],
}

pub struct PanelRenderer {
    pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    hdr_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    panel_bind_group: wgpu::BindGroup,
    fields_bgl: wgpu::BindGroupLayout,
    field_bgs: [[wgpu::BindGroup; 2]; 2],
    slot_stride: u32,
    f16: Option<PanelF16>,
}

fn ro_storage_frag(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn build_field_bgs(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &FluidBuffers,
    solid_uniform_buf: &wgpu::Buffer,
    boundary_uniform_buf: &wgpu::Buffer,
    t_pair: [&wgpu::Buffer; 2],
) -> [[wgpu::BindGroup; 2]; 2] {
    let u_pair = [&buffers.u.a, &buffers.u.b];
    let v_pair = [&buffers.v.a, &buffers.v.b];
    let temp_pair = [&buffers.temperature.a, &buffers.temperature.b];

    std::array::from_fn(|vs| {
        std::array::from_fn(|ts| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("display-fields-bg"),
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
                        resource: buffers.p.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buffers.omega.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: temp_pair[vs].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: t_pair[ts].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: buffers.stats.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: buffers.solid_fraction.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: solid_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: boundary_uniform_buf.as_entire_binding(),
                    },
                ],
            })
        })
    })
}

impl PanelRenderer {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        bloom_display_bgl: &wgpu::BindGroupLayout,
        gi_display_bgl: &wgpu::BindGroupLayout,
        buffers: &FluidBuffers,
        solid_uniform_buf: &wgpu::Buffer,
        boundary_uniform_buf: &wgpu::Buffer,
    ) -> Self {
        let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
        let raw_size = std::mem::size_of::<PanelUniform>() as u32;
        let slot_stride = raw_size.div_ceil(align) * align;

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("panel-uniform-buffer"),
            size: u64::from(slot_stride) * MAX_PANELS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let panel_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("panel-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(u64::from(raw_size)),
                },
                count: None,
            }],
        });

        let fields_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("display-fields-bgl"),
            entries: &[
                ro_storage_frag(0),
                ro_storage_frag(1),
                ro_storage_frag(2),
                ro_storage_frag(3),
                ro_storage_frag(4),
                ro_storage_frag(5),
                ro_storage_frag(6),
                ro_storage_frag(7),
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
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

        let panel_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("panel-bg"),
            layout: &panel_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform_buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(u64::from(raw_size)),
                }),
            }],
        });

        let t_pair = [&buffers.tracer.a, &buffers.tracer.b];
        let field_bgs = build_field_bgs(
            device,
            &fields_bgl,
            buffers,
            solid_uniform_buf,
            boundary_uniform_buf,
            t_pair,
        );

        let display_src = crate::fluid::tracer_f16::display_shader(false);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("display-shader"),
            source: wgpu::ShaderSource::Wgsl(display_src.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("panel-pipeline-layout"),
            bind_group_layouts: &[
                Some(&panel_bgl),
                Some(&fields_bgl),
                Some(bloom_display_bgl),
                Some(gi_display_bgl),
            ],
            immediate_size: 0,
        });

        let hdr_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("panel-hdr-pipeline-layout"),
            bind_group_layouts: &[
                Some(&panel_bgl),
                Some(&fields_bgl),
                Some(bloom_display_bgl),
                Some(gi_display_bgl),
            ],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("panel-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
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

        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("panel-composite-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_tracer_composite"),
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

        let hdr_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("panel-hdr-pipeline"),
            layout: Some(&hdr_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_tracer_hdr"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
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

        let f16 = if device.features().contains(wgpu::Features::SHADER_F16) {
            let src = crate::fluid::tracer_f16::display_shader(true);
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("display-f16-shader"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("panel-f16-pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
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
            let composite_pipeline =
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("panel-f16-composite-pipeline"),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_tracer_composite"),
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
            let hdr_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("panel-f16-hdr-pipeline"),
                layout: Some(&hdr_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_tracer_hdr"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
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
            let t16_pair = [&buffers.tracer_f16.a, &buffers.tracer_f16.b];
            let field_bgs = build_field_bgs(
                device,
                &fields_bgl,
                buffers,
                solid_uniform_buf,
                boundary_uniform_buf,
                t16_pair,
            );
            Some(PanelF16 {
                pipeline,
                composite_pipeline,
                hdr_pipeline,
                field_bgs,
            })
        } else {
            None
        };

        Self {
            pipeline,
            composite_pipeline,
            hdr_pipeline,
            uniform_buffer,
            panel_bind_group,
            fields_bgl,
            field_bgs,
            slot_stride,
            f16,
        }
    }

    pub fn rebind_fields(
        &mut self,
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        solid_uniform_buf: &wgpu::Buffer,
        boundary_uniform_buf: &wgpu::Buffer,
    ) {
        let t_pair = [&buffers.tracer.a, &buffers.tracer.b];
        self.field_bgs = build_field_bgs(
            device,
            &self.fields_bgl,
            buffers,
            solid_uniform_buf,
            boundary_uniform_buf,
            t_pair,
        );
        if let Some(f16) = &mut self.f16 {
            let t16_pair = [&buffers.tracer_f16.a, &buffers.tracer_f16.b];
            f16.field_bgs = build_field_bgs(
                device,
                &self.fields_bgl,
                buffers,
                solid_uniform_buf,
                boundary_uniform_buf,
                t16_pair,
            );
        }
    }

    pub fn write_panels(&self, queue: &wgpu::Queue, panels: &[PanelUniform]) {
        assert!(
            panels.len() <= MAX_PANELS,
            "panel count {} exceeds MAX_PANELS {}",
            panels.len(),
            MAX_PANELS
        );
        for (i, panel) in panels.iter().enumerate() {
            let offset = u64::from(self.slot_stride) * i as u64;
            queue.write_buffer(&self.uniform_buffer, offset, bytemuck::bytes_of(panel));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_tracer_hdr<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        bloom_dummy_bg: &'a wgpu::BindGroup,
        gi_bg: &'a wgpu::BindGroup,
        vel_swap: usize,
        tracer_swap: usize,
        use_f16: bool,
    ) {
        if use_f16 {
            let f16 = self.f16.as_ref().expect("f16 panel pipelines");
            pass.set_pipeline(&f16.hdr_pipeline);
            pass.set_bind_group(0, &self.panel_bind_group, &[0]);
            pass.set_bind_group(1, &f16.field_bgs[vel_swap][tracer_swap], &[]);
        } else {
            pass.set_pipeline(&self.hdr_pipeline);
            pass.set_bind_group(0, &self.panel_bind_group, &[0]);
            pass.set_bind_group(1, &self.field_bgs[vel_swap][tracer_swap], &[]);
        }
        pass.set_bind_group(2, bloom_dummy_bg, &[]);
        pass.set_bind_group(3, gi_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_main<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        panels: &[PanelUniform],
        bloom_bg: &'a wgpu::BindGroup,
        gi_bg: &'a wgpu::BindGroup,
        composite: bool,
        use_f16: bool,
        vel_swap: usize,
        tracer_swap: usize,
        surface_w: u32,
        surface_h: u32,
    ) {
        let Some(panel) = panels.first() else {
            return;
        };
        if use_f16 {
            let f16 = self.f16.as_ref().expect("f16 panel pipelines");
            pass.set_pipeline(if composite {
                &f16.composite_pipeline
            } else {
                &f16.pipeline
            });
            pass.set_bind_group(1, &f16.field_bgs[vel_swap][tracer_swap], &[]);
        } else {
            pass.set_pipeline(if composite {
                &self.composite_pipeline
            } else {
                &self.pipeline
            });
            pass.set_bind_group(1, &self.field_bgs[vel_swap][tracer_swap], &[]);
        }
        pass.set_bind_group(2, bloom_bg, &[]);
        pass.set_bind_group(3, gi_bg, &[]);
        self.draw_panel(pass, 0, panel, surface_w, surface_h);
        pass.set_scissor_rect(0, 0, surface_w, surface_h);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        panels: &[PanelUniform],
        bloom_bg: &'a wgpu::BindGroup,
        gi_bg: &'a wgpu::BindGroup,
        composite_main: bool,
        use_f16: bool,
        vel_swap: usize,
        tracer_swap: usize,
        surface_w: u32,
        surface_h: u32,
    ) {
        self.render_main(
            pass,
            panels,
            bloom_bg,
            gi_bg,
            composite_main,
            use_f16,
            vel_swap,
            tracer_swap,
            surface_w,
            surface_h,
        );
        self.render_range(
            pass,
            panels,
            1,
            panels.len(),
            bloom_bg,
            gi_bg,
            use_f16,
            vel_swap,
            tracer_swap,
            surface_w,
            surface_h,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_range<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        panels: &[PanelUniform],
        start: usize,
        end: usize,
        bloom_bg: &'a wgpu::BindGroup,
        gi_bg: &'a wgpu::BindGroup,
        use_f16: bool,
        vel_swap: usize,
        tracer_swap: usize,
        surface_w: u32,
        surface_h: u32,
    ) {
        if use_f16 {
            let f16 = self.f16.as_ref().expect("f16 panel pipelines");
            pass.set_pipeline(&f16.pipeline);
            pass.set_bind_group(1, &f16.field_bgs[vel_swap][tracer_swap], &[]);
        } else {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(1, &self.field_bgs[vel_swap][tracer_swap], &[]);
        }
        pass.set_bind_group(2, bloom_bg, &[]);
        pass.set_bind_group(3, gi_bg, &[]);
        let end = end.min(panels.len());
        for (i, panel) in panels.iter().enumerate().take(end).skip(start) {
            self.draw_panel(pass, i, panel, surface_w, surface_h);
        }
        pass.set_scissor_rect(0, 0, surface_w, surface_h);
    }

    fn draw_panel<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        index: usize,
        panel: &PanelUniform,
        surface_w: u32,
        surface_h: u32,
    ) {
        let x = (panel.rect_px[0].floor().max(0.0) as u32).min(surface_w);
        let y = (panel.rect_px[1].floor().max(0.0) as u32).min(surface_h);
        let max_w = surface_w.saturating_sub(x);
        let max_h = surface_h.saturating_sub(y);
        let w = (panel.rect_px[2].ceil().max(0.0) as u32).min(max_w);
        let h = (panel.rect_px[3].ceil().max(0.0) as u32).min(max_h);
        if w == 0 || h == 0 {
            return;
        }
        let dynamic_offset = self.slot_stride * index as u32;
        pass.set_scissor_rect(x, y, w, h);
        pass.set_bind_group(0, &self.panel_bind_group, &[dynamic_offset]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests;
