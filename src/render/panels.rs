use bytemuck::{Pod, Zeroable};

use crate::config::ViewLayoutState;
use crate::fluid::fields::FluidBuffers;
use crate::layout::WorkspaceLayout;
use crate::render::bloom::HDR_FORMAT;

pub const MAX_PANELS: usize = 5;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PanelUniform {
    pub rect_px: [f32; 4],
    pub grid_dims: [u32; 2],
    pub corner_radius_px: f32,
    pub view_mode: u32,
    pub pointer_uv: [f32; 2],
    pub brush_radius_uv: f32,
    pub refraction: f32,
    pub accent_rgb: [f32; 3],
    pub flags: u32,
    pub bloom: f32,
    pub _pad: [u32; 3],
}

#[allow(clippy::too_many_arguments)]
pub fn build_panel_uniforms(
    layout: &WorkspaceLayout,
    views: &ViewLayoutState,
    grid_dims: [u32; 2],
    ppp: f32,
    pointer_uv: [f32; 2],
    brush_radius_uv: f32,
    refraction: f32,
    bloom: f32,
    accent_rgb: [f32; 3],
    base_flags: u32,
) -> Vec<PanelUniform> {
    let mut out = Vec::with_capacity(MAX_PANELS);
    let main_px = layout.sim_viewport.scale(ppp);
    out.push(PanelUniform {
        rect_px: [main_px.x, main_px.y, main_px.w, main_px.h],
        grid_dims,
        corner_radius_px: 4.0 * ppp,
        view_mode: views.main as u32,
        pointer_uv,
        brush_radius_uv,
        refraction,
        accent_rgb,
        flags: base_flags | 4,
        bloom,
        _pad: [0; 3],
    });

    for (i, card_opt) in layout.diag_cards.iter().enumerate() {
        let Some(card) = card_opt else { continue };
        let px = card.scale(ppp);
        out.push(PanelUniform {
            rect_px: [px.x, px.y, px.w, px.h],
            grid_dims,
            corner_radius_px: 0.0,
            view_mode: views.diag_slots[i] as u32,
            pointer_uv,
            brush_radius_uv,
            refraction,
            accent_rgb,
            flags: base_flags,
            bloom: 0.0,
            _pad: [0; 3],
        });
    }
    out
}

pub struct PanelRenderer {
    pipeline: wgpu::RenderPipeline,
    hdr_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    panel_bind_group: wgpu::BindGroup,
    fields_bgl: wgpu::BindGroupLayout,
    field_bgs: [[wgpu::BindGroup; 2]; 2],
    slot_stride: u32,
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
) -> [[wgpu::BindGroup; 2]; 2] {
    let u_pair = [&buffers.u.a, &buffers.u.b];
    let v_pair = [&buffers.v.a, &buffers.v.b];
    let temp_pair = [&buffers.temperature.a, &buffers.temperature.b];
    let t_pair = [&buffers.tracer.a, &buffers.tracer.b];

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

        let field_bgs = build_field_bgs(
            device,
            &fields_bgl,
            buffers,
            solid_uniform_buf,
            boundary_uniform_buf,
        );

        let display_src = format!(
            "{}\n{}\n{}",
            crate::fluid::solid::SOLID_SDF_WGSL,
            include_str!("shaders/display_colormaps.wgsl"),
            include_str!("shaders/display.wgsl")
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("display-shader"),
            source: wgpu::ShaderSource::Wgsl(display_src.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("panel-pipeline-layout"),
            bind_group_layouts: &[Some(&panel_bgl), Some(&fields_bgl), Some(bloom_display_bgl)],
            immediate_size: 0,
        });

        let hdr_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("panel-hdr-pipeline-layout"),
            bind_group_layouts: &[Some(&panel_bgl), Some(&fields_bgl)],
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

        Self {
            pipeline,
            hdr_pipeline,
            uniform_buffer,
            panel_bind_group,
            fields_bgl,
            field_bgs,
            slot_stride,
        }
    }

    pub fn rebind_fields(
        &mut self,
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        solid_uniform_buf: &wgpu::Buffer,
        boundary_uniform_buf: &wgpu::Buffer,
    ) {
        self.field_bgs = build_field_bgs(
            device,
            &self.fields_bgl,
            buffers,
            solid_uniform_buf,
            boundary_uniform_buf,
        );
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

    pub fn render_tracer_hdr<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        vel_swap: usize,
        tracer_swap: usize,
    ) {
        pass.set_pipeline(&self.hdr_pipeline);
        pass.set_bind_group(0, &self.panel_bind_group, &[0]);
        pass.set_bind_group(1, &self.field_bgs[vel_swap][tracer_swap], &[]);
        pass.draw(0..3, 0..1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        panels: &[PanelUniform],
        bloom_bg: &'a wgpu::BindGroup,
        vel_swap: usize,
        tracer_swap: usize,
        surface_w: u32,
        surface_h: u32,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(1, &self.field_bgs[vel_swap][tracer_swap], &[]);
        pass.set_bind_group(2, bloom_bg, &[]);
        for (i, panel) in panels.iter().enumerate() {
            let x = (panel.rect_px[0].floor().max(0.0) as u32).min(surface_w);
            let y = (panel.rect_px[1].floor().max(0.0) as u32).min(surface_h);
            let max_w = surface_w.saturating_sub(x);
            let max_h = surface_h.saturating_sub(y);
            let w = (panel.rect_px[2].ceil().max(0.0) as u32).min(max_w);
            let h = (panel.rect_px[3].ceil().max(0.0) as u32).min(max_h);
            if w == 0 || h == 0 {
                continue;
            }
            let dynamic_offset = self.slot_stride * i as u32;
            pass.set_scissor_rect(x, y, w, h);
            pass.set_bind_group(0, &self.panel_bind_group, &[dynamic_offset]);
            pass.draw(0..3, 0..1);
        }
        pass.set_scissor_rect(0, 0, surface_w, surface_h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fluid::fields::GridDims;

    #[test]
    fn panel_uniform_matches_wgsl_layout() {
        assert_eq!(std::mem::size_of::<PanelUniform>(), 80);
        assert_eq!(std::mem::align_of::<PanelUniform>(), 4);
    }

    #[test]
    fn headless_panel_pipeline_builds_on_gpu() {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("headless GPU adapter must be available");

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gaslab-test-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .expect("headless GPU device creation failed");

        let buffers = FluidBuffers::new(&device, GridDims::new(64, 64));
        let solid_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-solid-uniform"),
            size: std::mem::size_of::<crate::fluid::solid::SolidUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bc_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-bc-uniform"),
            size: std::mem::size_of::<crate::fluid::boundary::BoundaryUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bloom = crate::render::bloom::BloomPipeline::new(&device);
        let renderer = PanelRenderer::new(
            &device,
            wgpu::TextureFormat::Bgra8Unorm,
            &bloom.display_bgl,
            &buffers,
            &solid_buf,
            &bc_buf,
        );
        let sample = PanelUniform {
            rect_px: [0.0, 0.0, 256.0, 256.0],
            grid_dims: [64, 64],
            corner_radius_px: 12.0,
            view_mode: 0,
            pointer_uv: [0.5, 0.5],
            brush_radius_uv: 0.05,
            refraction: 0.45,
            accent_rgb: [0.38, 0.92, 0.83],
            flags: 4,
            bloom: 0.25,
            _pad: [0; 3],
        };
        renderer.write_panels(&queue, &[sample]);
    }
}
