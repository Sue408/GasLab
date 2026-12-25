pub mod bloom;
#[cfg(test)]
mod golden_tests;
pub mod norm;
pub mod panels;
pub mod particles;
pub mod radiance;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_visual;

use bloom::BloomPipeline;
use egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use panels::{PanelRenderer, PanelUniform};
use particles::{ParticleRenderer, PivFrameConfig};
use radiance::{GiFrameConfig, RadianceRenderer};

use crate::fluid::fields::FluidBuffers;
use crate::gpu::profiler::RenderTsWriter;

pub struct Renderer {
    bloom: BloomPipeline,
    radiance: RadianceRenderer,
    panels: PanelRenderer,
    particles: ParticleRenderer,
    egui: EguiRenderer,
    pending_free: Vec<egui::TextureId>,
}

impl Renderer {
    pub fn bloom_cap_warning(&self) -> Option<(u32, u32)> {
        self.bloom.cap_warning()
    }

    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        buffers: &FluidBuffers,
        solid_uniform_buf: &wgpu::Buffer,
        boundary_uniform_buf: &wgpu::Buffer,
    ) -> Self {
        let bloom = BloomPipeline::new(device);
        let radiance = RadianceRenderer::new(device, buffers);
        let panels = PanelRenderer::new(
            device,
            target_format,
            &bloom.display_bgl,
            &radiance.display_bgl,
            buffers,
            solid_uniform_buf,
            boundary_uniform_buf,
        );
        let particles = ParticleRenderer::new(device, target_format, buffers);
        let egui = EguiRenderer::new(device, target_format, RendererOptions::default());
        Self {
            bloom,
            radiance,
            panels,
            particles,
            egui,
            pending_free: Vec::new(),
        }
    }

    /// Applies egui texture uploads immediately so they survive a failed surface acquisition.
    pub fn apply_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        delta: &mut egui::TexturesDelta,
    ) {
        for (id, deltas) in &delta.set {
            for d in deltas {
                self.egui.update_texture(device, queue, *id, d);
            }
        }
        delta.set.clear();
        self.pending_free.extend(delta.free.drain());
    }

    pub fn free_pending_textures(&mut self) {
        for id in self.pending_free.drain(..) {
            self.egui.free_texture(&id);
        }
    }

    pub fn rebind_fields(
        &mut self,
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        solid_uniform_buf: &wgpu::Buffer,
        boundary_uniform_buf: &wgpu::Buffer,
    ) {
        self.panels
            .rebind_fields(device, buffers, solid_uniform_buf, boundary_uniform_buf);
        self.particles.rebind_fields(device, buffers);
        self.radiance.rebind_fields(device, buffers);
    }

    pub fn reset_particles(&mut self) {
        self.particles.request_reset();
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
        clear_color: wgpu::Color,
        piv: Option<PivFrameConfig>,
        gi: Option<GiFrameConfig>,
    ) -> (Vec<wgpu::CommandBuffer>, Vec<egui::TextureId>) {
        self.encode_frame_profiled(
            device,
            queue,
            encoder,
            target_view,
            surface_w,
            surface_h,
            pixels_per_point,
            panel_uniforms,
            vel_swap,
            tracer_swap,
            egui_ctx,
            full_output,
            clear_color,
            piv,
            gi,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_frame_profiled(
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
        clear_color: wgpu::Color,
        piv: Option<PivFrameConfig>,
        gi: Option<GiFrameConfig>,
        ts: Option<RenderTsWriter<'_>>,
    ) -> (Vec<wgpu::CommandBuffer>, Vec<egui::TextureId>) {
        self.panels.write_panels(queue, panel_uniforms);
        let piv_active = piv.is_some_and(|c| c.enabled);
        if let Some(cfg) = piv {
            self.particles
                .encode_update(queue, encoder, cfg, vel_swap, ts);
        }
        self.radiance
            .encode_update(queue, encoder, gi, vel_swap, tracer_swap, ts);
        let gi_bg = self.radiance.display_bind_group();

        let use_f16 = panel_uniforms
            .first()
            .is_some_and(|p| (p.flags & 1024) != 0);
        let bloom_active = panel_uniforms.first().is_some_and(|p| {
            p.view_mode == 0
                && p.bloom > 0.001
                && crate::config::CanvasStyle::from_gpu_id(p.optics_mode & 7)
                    .is_some_and(crate::config::CanvasStyle::supports_bloom)
        });
        if bloom_active {
            let main_p = panel_uniforms[0];
            let half_res = (main_p.flags & 512) != 0;
            let scale = if half_res { 0.5 } else { 1.0 };
            let hdr_w = (main_p.rect_px[2].round() * scale).max(32.0) as u32;
            let hdr_h = (main_p.rect_px[3].round() * scale).max(32.0) as u32;
            self.bloom.ensure_targets(device, hdr_w, hdr_h);
            let bloom_dummy = self.bloom.display_bind_group(false);
            if let Some((hdr_view, _, _)) = self.bloom.hdr_target() {
                let mut hdr_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("tracer-hdr-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: ts.map(|w| w.render_writes(0)),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                self.panels.render_tracer_hdr(
                    &mut hdr_pass,
                    bloom_dummy,
                    gi_bg,
                    vel_swap,
                    tracer_swap,
                    use_f16,
                );
            }
            self.bloom.encode_mip_passes(encoder, ts);
        }

        let bloom_bg = self.bloom.display_bind_group(bloom_active);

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

        if ts.is_some() {
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("main-panel-render-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear_color),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: ts.map(|w| w.render_writes(10)),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                self.panels.render_main(
                    &mut pass,
                    panel_uniforms,
                    bloom_bg,
                    gi_bg,
                    bloom_active,
                    use_f16,
                    vel_swap,
                    tracer_swap,
                    surface_w,
                    surface_h,
                );
                if piv_active && let Some(main_p) = panel_uniforms.first() {
                    self.particles
                        .composite_main(&mut pass, main_p.rect_px, surface_w, surface_h);
                }
            }
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("diag-panels-render-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: ts.map(|w| w.render_writes(12)),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                self.panels.render_range(
                    &mut pass,
                    panel_uniforms,
                    1,
                    panel_uniforms.len(),
                    bloom_bg,
                    gi_bg,
                    use_f16,
                    vel_swap,
                    tracer_swap,
                    surface_w,
                    surface_h,
                );
            }
        } else {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("panels-render-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.panels.render_main(
                &mut pass,
                panel_uniforms,
                bloom_bg,
                gi_bg,
                bloom_active,
                use_f16,
                vel_swap,
                tracer_swap,
                surface_w,
                surface_h,
            );
            if piv_active && let Some(main_p) = panel_uniforms.first() {
                self.particles
                    .composite_main(&mut pass, main_p.rect_px, surface_w, surface_h);
            }
            self.panels.render_range(
                &mut pass,
                panel_uniforms,
                1,
                panel_uniforms.len(),
                bloom_bg,
                gi_bg,
                use_f16,
                vel_swap,
                tracer_swap,
                surface_w,
                surface_h,
            );
        }

        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui-render-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts.map(|w| w.render_writes(11)),
                occlusion_query_set: None,
                multiview_mask: None,
            });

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
