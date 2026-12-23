use crate::fluid::GpuFluid;
use crate::fluid::fields::{GridDims, SourceUniform, srgb_to_oklab};
use crate::render::bloom::BloomPipeline;
use crate::render::panels::{PanelRenderer, PanelUniform};

#[test]
fn headless_hdr_bloom_pipeline_executes_cleanly_on_gpu() {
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
        label: Some("gaslab-bloom-test-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .expect("headless GPU device creation failed");

    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    let bright = srgb_to_oklab([1.0, 0.92, 0.72]);
    let src = SourceUniform {
        pos_uv: [0.5, 0.5],
        prev_uv: [0.5, 0.5],
        radius_uv: 0.14,
        strength: 1.0,
        color_oklab: bright,
        mode: 1,
        dt: 0.1,
        vel_n: dims.vel_n,
        tracer_n: dims.tracer_n,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, 1.0 / 120.0, 0.0, 0.0, 0.0, src);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);

    let mut bloom = BloomPipeline::new(&device);
    let panels = PanelRenderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        &bloom.display_bgl,
        &fluid.buffers,
        &fluid.solid_uniform_buf,
        &fluid.boundary_uniform_buf,
    );
    let u = PanelUniform {
        rect_px: [0.0, 0.0, 128.0, 128.0],
        grid_dims: [64, 64],
        corner_radius_px: 12.0,
        view_mode: 0,
        pointer_uv: [-1.0, -1.0],
        brush_radius_uv: 0.05,
        refraction: 0.45,
        accent_rgb: [0.38, 0.92, 0.83],
        flags: 4,
        bloom: 0.5,
        _pad: [0; 3],
    };
    panels.write_panels(&queue, &[u]);

    bloom.ensure_targets(&device, 128, 128);
    if let Some((hdr_view, _, _)) = bloom.hdr_target() {
        let mut hdr_pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("test-hdr-pass"),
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
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        panels.render_tracer_hdr(
            &mut hdr_pass,
            fluid.vel_swap_index(),
            fluid.tracer_swap_index(),
        );
    }
    bloom.encode_mip_passes(&mut enc, None);

    let out_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test-out-tex"),
        size: wgpu::Extent3d {
            width: 128,
            height: 128,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("test-composite-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &out_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        panels.render(
            &mut pass,
            &[u],
            bloom.display_bind_group(true),
            fluid.vel_swap_index(),
            fluid.tracer_swap_index(),
            128,
            128,
        );
    }
    // Also exercise Daylight Paper optical mode across all 5 view modes (including compressible Schlieren/Mach)
    let mut light_panels = Vec::with_capacity(5);
    for vm in 0..5u32 {
        light_panels.push(PanelUniform {
            rect_px: [0.0, 0.0, 128.0, 128.0],
            grid_dims: [64, 64],
            corner_radius_px: 4.0,
            view_mode: vm,
            pointer_uv: [0.5, 0.5],
            brush_radius_uv: 0.05,
            refraction: 0.45,
            accent_rgb: [0.06, 0.46, 0.43],
            flags: 4 | 128 | 256,
            bloom: 0.0,
            _pad: [0; 3],
        });
    }
    panels.write_panels(&queue, &light_panels);
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("test-daylight-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &out_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        panels.render(
            &mut pass,
            &light_panels,
            bloom.display_bind_group(false),
            fluid.vel_swap_index(),
            fluid.tracer_swap_index(),
            128,
            128,
        );
    }
    queue.submit(std::iter::once(enc.finish()));
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
}
