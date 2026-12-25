use crate::fluid::GpuFluid;
use crate::fluid::fields::{GridDims, SourceUniform, srgb_to_oklab};
use crate::render::bloom::BloomPipeline;
use crate::render::panels::{PanelRenderer, PanelUniform};
use crate::test_support::create_headless_device;

#[test]
fn headless_hdr_bloom_pipeline_executes_cleanly_on_gpu() {
    let (device, queue) = create_headless_device();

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
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, 1.0 / 120.0, 0.0, 0.0, 0.0, src);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);

    let mut bloom = BloomPipeline::new(&device);
    let radiance = crate::render::radiance::RadianceRenderer::new(&device, &fluid.buffers);
    let panels = PanelRenderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        &bloom.display_bgl,
        &radiance.display_bgl,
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
        time_sec: 0.0,
        lic_strength: 0.0,
        optics_mode: 0,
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
            bloom.display_bind_group(false),
            radiance.display_bind_group(),
            fluid.vel_swap_index(),
            fluid.tracer_swap_index(),
            false,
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
            radiance.display_bind_group(),
            true,
            false,
            fluid.vel_swap_index(),
            fluid.tracer_swap_index(),
            128,
            128,
        );
    }
    // Exercise the f16 visual tracer display path (HDR + composite) with the same fields when supported.
    if device.features().contains(wgpu::Features::SHADER_F16) {
        let u_f16 = PanelUniform {
            flags: 4 | 1024,
            ..u
        };
        panels.write_panels(&queue, &[u_f16]);
        if let Some((hdr_view, _, _)) = bloom.hdr_target() {
            let mut hdr_pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test-hdr-f16-pass"),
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
                bloom.display_bind_group(false),
                radiance.display_bind_group(),
                fluid.vel_swap_index(),
                fluid.tracer_swap_index(),
                true,
            );
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test-composite-f16-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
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
                &[u_f16],
                bloom.display_bind_group(true),
                radiance.display_bind_group(),
                true,
                true,
                fluid.vel_swap_index(),
                fluid.tracer_swap_index(),
                128,
                128,
            );
        }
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
            time_sec: 0.0,
            lic_strength: 0.0,
            optics_mode: 1,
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
            radiance.display_bind_group(),
            false,
            false,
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

#[test]
fn bloom_targets_debounce_resize_and_clamp_explicitly() {
    let (device, _queue) = create_headless_device();
    let mut bloom = BloomPipeline::new(&device);
    bloom.ensure_targets(&device, 320, 240);
    assert_eq!(bloom.target_size(), Some((320, 240)));

    // First request at a new size is held; a second identical request commits it.
    bloom.ensure_targets(&device, 400, 300);
    assert_eq!(bloom.target_size(), Some((320, 240)));
    bloom.ensure_targets(&device, 400, 300);
    assert_eq!(bloom.target_size(), Some((400, 300)));

    // Oversized targets clamp to MAX_HDR_DIM and require the debounce frame as well.
    assert_eq!(bloom.cap_warning(), None);
    bloom.ensure_targets(&device, 3000, 1200);
    assert_eq!(bloom.cap_warning(), Some((3000, 1200)));
    bloom.ensure_targets(&device, 3000, 1200);
    assert_eq!(
        bloom.target_size(),
        Some((crate::render::bloom::MAX_HDR_DIM, 1200))
    );
    bloom.ensure_targets(&device, 400, 300);
    bloom.ensure_targets(&device, 400, 300);
    assert_eq!(bloom.cap_warning(), None);
    assert_eq!(bloom.target_size(), Some((400, 300)));
}

fn read_texture_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let row = width * 4;
    let padded_row =
        row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-frame-readback"),
        size: u64::from(padded_row) * u64::from(height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(enc.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        tx.send(res).expect("frame readback send failed");
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv()
        .expect("frame readback channel closed")
        .expect("frame readback map failed");
    let data = slice.get_mapped_range().expect("frame readback mapped");
    let mut out = Vec::with_capacity((row * height) as usize);
    for y in 0..height as usize {
        let start = y * padded_row as usize;
        out.extend_from_slice(&data[start..start + row as usize]);
    }
    drop(data);
    staging.unmap();
    out
}

fn render_panel_frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut crate::render::Renderer,
    fluid: &GpuFluid,
    grid_dims: [u32; 2],
    view_mode: u32,
    flags: u32,
) -> Vec<u8> {
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test-flag-target"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let egui_ctx = egui::Context::default();
    let mut full_output = egui_ctx.run_ui(egui::RawInput::default(), |_ui| {});
    renderer.apply_textures(device, queue, &mut full_output.textures_delta);
    let panel = PanelUniform {
        rect_px: [0.0, 0.0, 64.0, 64.0],
        grid_dims,
        corner_radius_px: 0.0,
        view_mode,
        pointer_uv: [-1.0, -1.0],
        brush_radius_uv: 0.05,
        refraction: 0.0,
        accent_rgb: [0.0; 3],
        flags: 4 | flags,
        bloom: 0.0,
        time_sec: 0.0,
        lic_strength: 0.0,
        optics_mode: 0,
    };
    let mut enc = device.create_command_encoder(&Default::default());
    let (extra, _) = renderer.encode_frame(
        device,
        queue,
        &mut enc,
        &view,
        64,
        64,
        1.0,
        &[panel],
        fluid.vel_swap_index(),
        fluid.tracer_swap_index(),
        &egui_ctx,
        full_output,
        wgpu::Color::BLACK,
        None,
        None,
    );
    queue.submit(extra.into_iter().chain(std::iter::once(enc.finish())));
    read_texture_rgba(device, queue, &target, 64, 64)
}

#[test]
fn f16_panel_flag_routes_display_to_live_f16_tracer() {
    let (device, queue) = create_headless_device();
    if !device.features().contains(wgpu::Features::SHADER_F16) {
        crate::test_support::report_skip(
            "f16_panel_flag_routes_display_to_live_f16_tracer",
            "adapter does not expose SHADER_F16",
        );
        return;
    }
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.set_tracer_f16(&mut enc, true);
    queue.submit(std::iter::once(enc.finish()));

    // Write only through the f16 path; the f32 tracer buffer stays empty.
    let src = SourceUniform {
        pos_uv: [0.50, 0.50],
        prev_uv: [0.50, 0.50],
        radius_uv: 0.22,
        strength: 1.0,
        color_oklab: srgb_to_oklab([1.0, 0.45, 0.15]),
        mode: 1,
        dt: 1.0 / 120.0,
        ..Default::default()
    };
    fluid.write_solid_uniform(&queue, 0.02, &[], None);
    fluid.write_step_uniforms(&queue, 1.0 / 120.0, 0.0, 0.0, 0.0, src);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    let mut renderer = crate::render::Renderer::new(
        &device,
        wgpu::TextureFormat::Rgba8Unorm,
        &fluid.buffers,
        &fluid.solid_uniform_buf,
        &fluid.boundary_uniform_buf,
    );
    let luma = |px: &[u8]| -> u64 {
        px.as_chunks::<4>()
            .0
            .iter()
            .map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]))
            .sum()
    };
    let f32_px = render_panel_frame(&device, &queue, &mut renderer, &fluid, [64, 64], 0, 0);
    let f16_px = render_panel_frame(&device, &queue, &mut renderer, &fluid, [64, 64], 0, 1024);
    let l32 = luma(&f32_px);
    let l16 = luma(&f16_px);
    let delta: u64 = f16_px
        .iter()
        .zip(&f32_px)
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    assert!(
        l16 > l32 + 50_000 && delta > 50_000,
        "flags bit10 failed to route display to live f16 tracer: f32_luma={l32}, f16_luma={l16}, delta={delta}"
    );
}

fn frame_luma(px: &[u8]) -> u64 {
    px.as_chunks::<4>()
        .0
        .iter()
        .map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]))
        .sum()
}

#[test]
fn grid_rebuild_rebinds_renderer_to_new_fluid_buffers() {
    let (device, queue) = create_headless_device();
    let mut fluid = GpuFluid::new(&device, GridDims::new(32, 32));
    let mut renderer = crate::render::Renderer::new(
        &device,
        wgpu::TextureFormat::Rgba8Unorm,
        &fluid.buffers,
        &fluid.solid_uniform_buf,
        &fluid.boundary_uniform_buf,
    );
    let first = render_panel_frame(&device, &queue, &mut renderer, &fluid, [32, 32], 0, 0);
    assert!(frame_luma(&first) > 0);

    // App::render uses the same helper to rebuild the fluid and rebind renderer field buffers.
    use crate::config::{PressureSolverKind, SolverMode};
    use crate::fluid::boundary::BoundaryConfig;
    let boundary = BoundaryConfig::wind_tunnel(0.5);
    let rebuilt = crate::app::frame::rebuild_fluid_if_dims_changed(
        &device,
        &mut fluid,
        &mut renderer,
        GridDims::new(64, 64),
        SolverMode::Incompressible,
        PressureSolverKind::Rbgs,
        0.002,
        2.0,
        true,
        &boundary,
    );
    assert!(rebuilt);
    assert!(!crate::app::frame::rebuild_fluid_if_dims_changed(
        &device,
        &mut fluid,
        &mut renderer,
        GridDims::new(64, 64),
        SolverMode::Incompressible,
        PressureSolverKind::Rbgs,
        0.002,
        2.0,
        true,
        &boundary,
    ));
    assert_eq!(fluid.dims(), GridDims::new(64, 64));
    assert_eq!(fluid.solver_mode, SolverMode::Incompressible);
    assert_eq!(fluid.pressure_solver, PressureSolverKind::Rbgs);
    assert_eq!(fluid.viscosity, 0.002);
    assert_eq!(fluid.domain_m, 2.0);
    assert!(fluid.tracer_single_pass);
    assert_eq!(fluid.boundary.ports.len(), 2);
    fluid.write_boundary_uniform(&queue, None, None);

    let base = render_panel_frame(&device, &queue, &mut renderer, &fluid, [64, 64], 0, 0);
    let src = SourceUniform {
        pos_uv: [0.50, 0.50],
        prev_uv: [0.50, 0.50],
        radius_uv: 0.24,
        strength: 1.0,
        color_oklab: srgb_to_oklab([1.0, 0.45, 0.15]),
        mode: 1,
        dt: 1.0 / 120.0,
        ..Default::default()
    };
    fluid.write_solid_uniform(&queue, 0.02, &[], None);
    fluid.write_step_uniforms(&queue, 1.0 / 120.0, 0.0, 0.0, 0.0, src);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));
    assert_eq!(fluid.dims(), GridDims::new(64, 64));

    let lit = render_panel_frame(&device, &queue, &mut renderer, &fluid, [64, 64], 0, 0);
    assert!(
        frame_luma(&lit) > frame_luma(&base) + 20_000,
        "renderer still reads stale pre-rebuild buffers: base={}, lit={}",
        frame_luma(&base),
        frame_luma(&lit)
    );
}

#[test]
fn shader_view_modes_render_distinct_nonempty_frames() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.write_boundary_uniform(&queue, None, None);
    let sources = [
        SourceUniform {
            pos_uv: [0.52, 0.50],
            prev_uv: [0.40, 0.50],
            delta_uv: [0.12, 0.0],
            radius_uv: 0.12,
            strength: 1.0,
            mode: 3,
            dt: 1.0 / 120.0,
            ..Default::default()
        },
        SourceUniform {
            pos_uv: [0.50, 0.50],
            prev_uv: [0.50, 0.50],
            radius_uv: 0.16,
            strength: 1.0,
            color_oklab: srgb_to_oklab([1.0, 0.45, 0.15]),
            mode: 1,
            dt: 1.0 / 120.0,
            ..Default::default()
        },
        SourceUniform {
            pos_uv: [0.45, 0.55],
            prev_uv: [0.45, 0.55],
            radius_uv: 0.12,
            strength: 1.5,
            mode: 4,
            dt: 1.0 / 120.0,
            ..Default::default()
        },
    ];
    for src in sources {
        fluid.write_solid_uniform(&queue, 0.02, &[], None);
        fluid.write_step_uniforms(&queue, 1.0 / 120.0, 0.0, 0.0, 0.0, src);
        let mut enc = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut enc, 0.0, 0.0, true);
        queue.submit(std::iter::once(enc.finish()));
    }

    let mut renderer = crate::render::Renderer::new(
        &device,
        wgpu::TextureFormat::Rgba8Unorm,
        &fluid.buffers,
        &fluid.solid_uniform_buf,
        &fluid.boundary_uniform_buf,
    );
    let mut frames = Vec::new();
    for view_mode in 0..=4 {
        let pixels = render_panel_frame(
            &device,
            &queue,
            &mut renderer,
            &fluid,
            [64, 64],
            view_mode,
            0,
        );
        let luma = frame_luma(&pixels);
        assert!(
            luma > 10_000,
            "view mode {view_mode} rendered essentially empty: luma={luma}"
        );
        frames.push(pixels);
    }
    for a in 0..frames.len() {
        for b in (a + 1)..frames.len() {
            let diff: u64 = frames[a]
                .iter()
                .zip(&frames[b])
                .map(|(x, y)| u64::from(x.abs_diff(*y)))
                .sum();
            assert!(
                diff > 10_000,
                "view modes {a} and {b} rendered indistinguishable frames (diff={diff})"
            );
        }
    }
}
