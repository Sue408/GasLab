use bytemuck::{Pod, Zeroable};

pub const MAX_PANELS: usize = 5;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PanelUniform {
    pub rect_px: [f32; 4],
    pub surface_size: [f32; 2],
    pub corner_radius_px: f32,
    pub view_mode: u32,
    pub pointer_uv: [f32; 2],
    pub brush_radius_uv: f32,
    pub time_sec: f32,
    pub accent_rgb: [f32; 3],
    pub flags: u32,
}

pub struct PanelRenderer {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    slot_stride: u32,
}

impl PanelRenderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
        let raw_size = std::mem::size_of::<PanelUniform>() as u32;
        let slot_stride = raw_size.div_ceil(align) * align;

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("panel-uniform-buffer"),
            size: u64::from(slot_stride) * MAX_PANELS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("panel-bg"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform_buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(u64::from(raw_size)),
                }),
            }],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("display-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/display.wgsl").into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("panel-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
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

        Self {
            pipeline,
            uniform_buffer,
            bind_group,
            slot_stride,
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

    pub fn render<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        panels: &[PanelUniform],
        surface_w: u32,
        surface_h: u32,
    ) {
        pass.set_pipeline(&self.pipeline);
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
            pass.set_bind_group(0, &self.bind_group, &[dynamic_offset]);
            pass.draw(0..3, 0..1);
        }
        pass.set_scissor_rect(0, 0, surface_w, surface_h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panel_uniform_matches_wgsl_layout() {
        assert_eq!(std::mem::size_of::<PanelUniform>(), 64);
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

        let renderer = PanelRenderer::new(&device, wgpu::TextureFormat::Bgra8UnormSrgb);
        let sample = PanelUniform {
            rect_px: [0.0, 0.0, 256.0, 256.0],
            surface_size: [256.0, 256.0],
            corner_radius_px: 12.0,
            view_mode: 0,
            pointer_uv: [0.5, 0.5],
            brush_radius_uv: 0.05,
            time_sec: 1.0,
            accent_rgb: [0.38, 0.92, 0.83],
            flags: 4,
        };
        renderer.write_panels(&queue, &[sample]);
    }
}
