use crate::config::PivStyle;
use crate::fluid::GpuFluid;
use crate::fluid::fields::{GridDims, SourceUniform, srgb_to_oklab};
use crate::render::Renderer;
use crate::render::panels::PanelUniform;
use crate::render::particles::PivFrameConfig;
use crate::render::radiance::GiFrameConfig;
use crate::test_support::create_headless_device;

fn render_custom_frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut Renderer,
    fluid: &GpuFluid,
    panel: PanelUniform,
    piv: Option<PivFrameConfig>,
    gi: Option<GiFrameConfig>,
) -> Vec<u8> {
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("visual-test-target"),
        size: wgpu::Extent3d {
            width: 128,
            height: 128,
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
    let mut enc = device.create_command_encoder(&Default::default());
    let (extra, _) = renderer.encode_frame(
        device,
        queue,
        &mut enc,
        &view,
        128,
        128,
        1.0,
        &[panel],
        fluid.vel_swap_index(),
        fluid.tracer_swap_index(),
        &egui_ctx,
        full_output,
        wgpu::Color::BLACK,
        piv,
        gi,
    );
    queue.submit(extra.into_iter().chain(std::iter::once(enc.finish())));

    let row = 128 * 4;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("visual-test-readback"),
        size: u64::from(row * 128),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc2 = device.create_command_encoder(&Default::default());
    enc2.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(128),
            },
        },
        wgpu::Extent3d {
            width: 128,
            height: 128,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(enc2.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        tx.send(res).expect("send");
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().expect("recv").expect("map");
    let data = slice.get_mapped_range().expect("mapped");
    let out = data.to_vec();
    drop(data);
    staging.unmap();
    out
}

fn pixel_diff(a: &[u8], b: &[u8]) -> u64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| u64::from(x.abs_diff(*y)))
        .sum()
}

#[test]
fn v1_v2_v3_optics_lic_and_piv_particles_render_distinct_outputs_on_gpu() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.write_boundary_uniform(&queue, None, None);

    // Seed flow, smoke, and temperature so V1/V2/V3 all have rich signal.
    let sources = [
        SourceUniform {
            pos_uv: [0.55, 0.50],
            prev_uv: [0.35, 0.50],
            delta_uv: [0.20, 0.0],
            radius_uv: 0.16,
            strength: 1.4,
            mode: 3,
            dt: 1.0 / 60.0,
            ..Default::default()
        },
        SourceUniform {
            pos_uv: [0.50, 0.50],
            prev_uv: [0.50, 0.50],
            radius_uv: 0.18,
            strength: 1.2,
            color_oklab: srgb_to_oklab([0.2, 0.85, 0.78]),
            mode: 1,
            dt: 1.0 / 60.0,
            ..Default::default()
        },
        SourceUniform {
            pos_uv: [0.50, 0.50],
            prev_uv: [0.50, 0.50],
            radius_uv: 0.16,
            strength: 1.8,
            mode: 4,
            dt: 1.0 / 60.0,
            ..Default::default()
        },
    ];
    for src in sources {
        fluid.write_solid_uniform(&queue, 0.02, &[], None);
        fluid.write_step_uniforms(&queue, 1.0 / 60.0, 0.0, 0.0, 0.0, src);
        let mut enc = device.create_command_encoder(&Default::default());
        fluid.encode_step(&mut enc, 0.0, 0.0, true);
        queue.submit(std::iter::once(enc.finish()));
    }

    let mut renderer = Renderer::new(
        &device,
        wgpu::TextureFormat::Rgba8Unorm,
        &fluid.buffers,
        &fluid.solid_uniform_buf,
        &fluid.boundary_uniform_buf,
    );
    let base_panel = PanelUniform {
        rect_px: [0.0, 0.0, 128.0, 128.0],
        grid_dims: [64, 64],
        corner_radius_px: 0.0,
        view_mode: 0,
        pointer_uv: [-1.0, -1.0],
        brush_radius_uv: 0.05,
        refraction: 0.45,
        accent_rgb: [0.2, 0.8, 0.7],
        flags: 4,
        bloom: 0.0,
        time_sec: 1.0,
        lic_strength: 0.0,
        optics_mode: 0,
    };

    // V1: All 5 cohesive CanvasStyle presets (Darkroom, Publication, WindTunnel, SoapFilm, Thermal)
    // render visibly distinct Tracer views and distinct Velocity diagnostic views.
    let mut tracer_frames = Vec::new();
    let mut vel_frames = Vec::new();
    for style_id in 0..5u32 {
        tracer_frames.push(render_custom_frame(
            &device,
            &queue,
            &mut renderer,
            &fluid,
            PanelUniform {
                view_mode: 0,
                optics_mode: style_id,
                ..base_panel
            },
            None,
            None,
        ));
        vel_frames.push(render_custom_frame(
            &device,
            &queue,
            &mut renderer,
            &fluid,
            PanelUniform {
                view_mode: 1,
                optics_mode: style_id,
                ..base_panel
            },
            None,
            None,
        ));
    }
    for s in 1..5usize {
        assert!(
            pixel_diff(&tracer_frames[0], &tracer_frames[s]) > 4_000,
            "CanvasStyle {s} Tracer view should visibly differ from Darkroom"
        );
        assert!(
            pixel_diff(&vel_frames[0], &vel_frames[s]) > 10_000,
            "CanvasStyle {s} Velocity view should visibly differ from Darkroom"
        );
    }

    // V2: Animated LIC visibly modulates Velocity view
    let vel_plain = render_custom_frame(
        &device,
        &queue,
        &mut renderer,
        &fluid,
        PanelUniform {
            view_mode: 1,
            lic_strength: 0.0,
            ..base_panel
        },
        None,
        None,
    );
    let vel_lic = render_custom_frame(
        &device,
        &queue,
        &mut renderer,
        &fluid,
        PanelUniform {
            view_mode: 1,
            lic_strength: 0.85,
            ..base_panel
        },
        None,
        None,
    );
    assert!(
        pixel_diff(&vel_plain, &vel_lic) > 8_000,
        "Animated LIC oil-flow should visibly modulate Velocity view"
    );

    // V3: GPU PIV particles advect and composite visibly onto main viewport
    let piv_cfg = PivFrameConfig {
        enabled: true,
        count_k: 32,
        style: PivStyle::Laser,
        trail: 0.75,
        inertia: 0.25,
        dt: 1.0 / 60.0,
        age_dt: 1.0 / 60.0,
        max_speed: 1.0,
        time_sec: 1.0,
        vel_n: 64,
        paused: false,
        is_light: false,
        reset: false,
        rect_px: [0.0, 0.0, 128.0, 128.0],
        corner_radius_px: 0.0,
    };
    let _ = render_custom_frame(
        &device,
        &queue,
        &mut renderer,
        &fluid,
        base_panel,
        Some(piv_cfg),
        None,
    );
    let piv_px = render_custom_frame(
        &device,
        &queue,
        &mut renderer,
        &fluid,
        base_panel,
        Some(PivFrameConfig {
            time_sec: 1.02,
            ..piv_cfg
        }),
        None,
    );
    assert!(
        pixel_diff(&tracer_frames[0], &piv_px) > 15_000,
        "PIV laser particle overlay should visibly composite onto main viewport"
    );

    // V4: 2D Radiance Cascades GI + volumetric self-shadowing visibly lights & shadows Tracer view
    let gi_cfg = GiFrameConfig {
        enabled: true,
        chamber_light: 0.85,
        shadow_depth: 0.85,
        fire_gi: 1.25,
        vel_n: 64,
        tracer_n: 64,
        is_compressible: false,
        use_f16: false,
    };
    let gi_px = render_custom_frame(
        &device,
        &queue,
        &mut renderer,
        &fluid,
        base_panel,
        None,
        Some(gi_cfg),
    );
    assert!(
        pixel_diff(&tracer_frames[0], &gi_px) > 12_000,
        "2D Radiance Cascades GI should visibly illuminate & shadow the Tracer chamber"
    );
}

#[test]
fn gi_with_f16_tracer_lights_and_shadows_the_chamber() {
    let (device, queue) = create_headless_device();
    if !device.features().contains(wgpu::Features::SHADER_F16) {
        crate::test_support::report_skip(
            "gi_with_f16_tracer_lights_and_shadows_the_chamber",
            "adapter does not expose SHADER_F16",
        );
        return;
    }
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.write_boundary_uniform(&queue, None, None);
    fluid.write_solid_uniform(&queue, 0.02, &[], None);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.set_tracer_f16(&mut enc, true);
    queue.submit(std::iter::once(enc.finish()));

    let src = SourceUniform {
        pos_uv: [0.50, 0.50],
        prev_uv: [0.50, 0.50],
        radius_uv: 0.16,
        strength: 1.4,
        color_oklab: srgb_to_oklab([0.85, 0.35, 0.15]),
        mode: 1,
        dt: 1.0 / 60.0,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, 1.0 / 60.0, 0.0, 0.0, 0.0, src);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    let mut renderer = Renderer::new(
        &device,
        wgpu::TextureFormat::Rgba8Unorm,
        &fluid.buffers,
        &fluid.solid_uniform_buf,
        &fluid.boundary_uniform_buf,
    );
    let panel = PanelUniform {
        rect_px: [0.0, 0.0, 128.0, 128.0],
        grid_dims: [64, 64],
        corner_radius_px: 0.0,
        view_mode: 0,
        pointer_uv: [-1.0, -1.0],
        brush_radius_uv: 0.05,
        refraction: 0.35,
        accent_rgb: [0.2, 0.8, 0.7],
        flags: 4 | 1024,
        bloom: 0.0,
        time_sec: 1.0,
        lic_strength: 0.0,
        optics_mode: 0,
    };
    let plain = render_custom_frame(&device, &queue, &mut renderer, &fluid, panel, None, None);
    let lit = render_custom_frame(
        &device,
        &queue,
        &mut renderer,
        &fluid,
        panel,
        None,
        Some(GiFrameConfig {
            enabled: true,
            chamber_light: 0.85,
            shadow_depth: 0.85,
            fire_gi: 1.25,
            vel_n: 64,
            tracer_n: 64,
            is_compressible: false,
            use_f16: true,
        }),
    );
    assert!(
        pixel_diff(&plain, &lit) > 8_000,
        "GI with f16 tracer must visibly light/shadow the chamber"
    );
}
