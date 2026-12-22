pub mod panels;

use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use panels::{PanelRenderer, PanelUniform};

use crate::fluid::fields::FluidBuffers;

pub struct Renderer {
    panels: PanelRenderer,
    egui: EguiRenderer,
}

impl Renderer {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        buffers: &FluidBuffers,
        solid_uniform_buf: &wgpu::Buffer,
    ) -> Self {
        let panels = PanelRenderer::new(device, target_format, buffers, solid_uniform_buf);
        let egui = EguiRenderer::new(device, target_format, RendererOptions::default());
        Self { panels, egui }
    }

    pub fn rebind_fields(
        &mut self,
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        solid_uniform_buf: &wgpu::Buffer,
    ) {
        self.panels
            .rebind_fields(device, buffers, solid_uniform_buf);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        surface_w: u32,
        surface_h: u32,
        pixels_per_point: f32,
        panel_uniforms: &[PanelUniform],
        vel_swap: usize,
        tracer_swap: usize,
        egui_ctx: &egui::Context,
        full_output: egui::FullOutput,
    ) -> (Vec<wgpu::CommandBuffer>, Vec<egui::TextureId>) {
        self.panels.write_panels(queue, panel_uniforms);

        let screen_desc = ScreenDescriptor {
            size_in_pixels: [surface_w, surface_h],
            pixels_per_point,
        };

        for (id, deltas) in &full_output.textures_delta.set {
            for delta in deltas {
                self.egui.update_texture(device, queue, *id, delta);
            }
        }

        let paint_jobs = egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        let extra_cmds =
            self.egui
                .update_buffers(device, queue, encoder, &paint_jobs, &screen_desc);

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main-render-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 4.0 / 255.0,
                            g: 6.0 / 255.0,
                            b: 10.0 / 255.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            self.panels.render(
                &mut pass,
                panel_uniforms,
                vel_swap,
                tracer_swap,
                surface_w,
                surface_h,
            );

            let mut pass = pass.forget_lifetime();
            self.egui.render(&mut pass, &paint_jobs, &screen_desc);
        }

        (
            extra_cmds,
            full_output.textures_delta.free.iter().copied().collect(),
        )
    }

    pub fn free_textures(&mut self, ids: &[egui::TextureId]) {
        for id in ids {
            self.egui.free_texture(id);
        }
    }
}
