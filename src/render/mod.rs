pub mod panels;

use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use panels::{PanelRenderer, PanelUniform};

pub struct Renderer {
    panels: PanelRenderer,
    egui: EguiRenderer,
}

impl Renderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let panels = PanelRenderer::new(device, target_format);
        let egui = EguiRenderer::new(device, target_format, RendererOptions::default());
        Self { panels, egui }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        surface_w: u32,
        surface_h: u32,
        pixels_per_point: f32,
        panel_uniforms: &[PanelUniform],
        egui_ctx: &egui::Context,
        full_output: egui::FullOutput,
    ) {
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

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("frame-encoder"),
        });

        let extra_cmds =
            self.egui
                .update_buffers(device, queue, &mut encoder, &paint_jobs, &screen_desc);

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main-render-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.002,
                            g: 0.004,
                            b: 0.008,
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

            self.panels
                .render(&mut pass, panel_uniforms, surface_w, surface_h);

            let mut pass = pass.forget_lifetime();
            self.egui.render(&mut pass, &paint_jobs, &screen_desc);
        }

        queue.submit(
            extra_cmds
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );

        for id in &full_output.textures_delta.free {
            self.egui.free_texture(id);
        }
    }
}
