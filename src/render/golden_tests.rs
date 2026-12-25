use std::path::PathBuf;

use crate::config::{CanvasStyle, FIXED_DT, PressureSolverKind, SimConfig, SolverMode};
use crate::fluid::GpuFluid;
use crate::fluid::boundary::BoundaryConfig;
use crate::fluid::emitter::EmitterGpu;
use crate::fluid::fields::{GridDims, SourceUniform, srgb_to_oklab};
use crate::fluid::solid::ShapeGpu;
use crate::presets::PresetId;
use crate::render::Renderer;
use crate::render::panels::PanelUniform;
use crate::scene::SceneObjects;
use crate::test_support::create_headless_device;

const SIZE: u32 = 64;
const SIZE_USIZE: usize = 64;

fn golden_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden")
        .join(format!("{name}.ppm"))
}

fn encode_ppm(rgba: &[u8]) -> Vec<u8> {
    let mut out = format!("P6\n{SIZE} {SIZE}\n255\n").into_bytes();
    out.reserve(SIZE_USIZE * SIZE_USIZE * 3);
    for px in rgba.as_chunks::<4>().0 {
        out.extend_from_slice(&px[..3]);
    }
    out
}

fn decode_ppm(bytes: &[u8]) -> (usize, usize, Vec<u8>) {
    let header = format!(
        "P6
{SIZE} {SIZE}
255
"
    );
    assert!(
        bytes.starts_with(header.as_bytes()),
        "golden PPM header must be {header:?}"
    );
    (SIZE_USIZE, SIZE_USIZE, bytes[header.len()..].to_vec())
}

fn check_golden(name: &str, rgba: &[u8]) {
    assert_eq!(rgba.len(), SIZE_USIZE * SIZE_USIZE * 4);
    let rgb = encode_ppm(rgba);
    let path = golden_path(name);
    if std::env::var("GASLAB_UPDATE_GOLDENS").is_ok_and(|v| v == "1") {
        std::fs::create_dir_all(path.parent().expect("golden parent")).expect("create golden dir");
        std::fs::write(&path, rgb).expect("write golden");
        return;
    }
    let bytes = std::fs::read(&path).unwrap_or_else(|e| {
        panic!(
            "missing golden {} ({e}); regenerate with GASLAB_UPDATE_GOLDENS=1 cargo test --lib golden",
            path.display()
        )
    });
    let (w, h, expected) = decode_ppm(&bytes);
    assert_eq!((w, h), (SIZE_USIZE, SIZE_USIZE), "golden {name} size");
    let actual = &rgb[format!("P6\n{SIZE} {SIZE}\n255\n").len()..];
    assert_eq!(
        expected.len(),
        SIZE_USIZE * SIZE_USIZE * 3,
        "golden {name} byte length must match {SIZE}x{SIZE} RGB"
    );
    assert_eq!(actual.len(), expected.len(), "golden {name} actual length");
    let mut sum = 0u64;
    let mut max = 0u8;
    let mut changed = 0usize;
    for (a, e) in actual.iter().zip(expected.iter()) {
        let d = a.abs_diff(*e);
        sum += u64::from(d);
        max = max.max(d);
        if d > 32 {
            changed += 1;
        }
    }
    let mean = sum as f64 / actual.len() as f64;
    let pct = 100.0 * changed as f64 / actual.len() as f64;
    assert!(
        mean <= 2.0 && pct <= 1.0,
        "golden {name} differs: mean_abs={mean:.3}/255 max={max}/255 changed>32={pct:.3}% (path {})",
        path.display()
    );
}

struct FrameResult {
    rgba: Vec<u8>,
}

fn render_frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut Renderer,
    fluid: &GpuFluid,
    panel: PanelUniform,
) -> FrameResult {
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("golden-target"),
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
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
        SIZE,
        SIZE,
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

    let row = SIZE * 4;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("golden-readback"),
        size: u64::from(row * SIZE),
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
                rows_per_image: Some(SIZE),
            },
        },
        wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(enc2.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        tx.send(res).expect("golden map send");
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().expect("golden map recv").expect("golden map");
    let data = slice.get_mapped_range().expect("golden mapped");
    let rgba = data.to_vec();
    drop(data);
    staging.unmap();
    FrameResult { rgba }
}

fn base_panel(view_mode: u32, style: CanvasStyle, flags: u32, bloom: f32) -> PanelUniform {
    PanelUniform {
        rect_px: [0.0, 0.0, SIZE as f32, SIZE as f32],
        grid_dims: [64, 64],
        corner_radius_px: 4.0,
        view_mode,
        pointer_uv: [-1.0, -1.0],
        brush_radius_uv: 0.05,
        refraction: 0.35,
        accent_rgb: [0.2, 0.8, 0.7],
        flags: 4 | flags,
        bloom,
        time_sec: 1.0,
        lic_strength: 0.0,
        optics_mode: style.gpu_id(),
    }
}

fn renderer_for(device: &wgpu::Device, fluid: &GpuFluid) -> Renderer {
    Renderer::new(
        device,
        wgpu::TextureFormat::Rgba8Unorm,
        &fluid.buffers,
        &fluid.solid_uniform_buf,
        &fluid.boundary_uniform_buf,
    )
}

fn seed_low_mach_scene(device: &wgpu::Device, queue: &wgpu::Queue) -> GpuFluid {
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(device, dims);
    fluid.solver_mode = SolverMode::Incompressible;
    fluid.pressure_solver = PressureSolverKind::Multigrid;
    fluid.boundary = BoundaryConfig::closed();
    fluid.write_boundary_uniform(queue, None, None);
    let shape = ShapeGpu::circle(0.63, 0.48, 0.075);
    fluid.write_solid_uniform(queue, 0.02, &[shape], None);
    let smoke_col = srgb_to_oklab([0.18, 0.82, 0.72]);
    let emitters = [
        EmitterGpu::smoke_jet([0.30, 0.50], [1.0, 0.0], 0.75, 0.045, 1.15, smoke_col),
        EmitterGpu::smoke([0.34, 0.36], 0.035, 0.55, srgb_to_oklab([0.55, 0.45, 0.95])),
        EmitterGpu::thermal([0.48, 0.64], 0.05, 1.4),
    ];
    fluid.write_emitter_uniform_at(queue, FIXED_DT, 0.0, &emitters);
    fluid.write_step_uniforms(queue, FIXED_DT, 0.15, 1.2, 0.06, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..16 {
        fluid.encode_step(&mut enc, 0.15, 1.2, false);
    }
    fluid.schedule_stats_copy(&mut enc);
    queue.submit(std::iter::once(enc.finish()));
    fluid.begin_stats_map();
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    fluid.poll_stats(device);
    fluid
}

fn seed_supersonic_scene(device: &wgpu::Device, queue: &wgpu::Queue) -> GpuFluid {
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(device, dims);
    let mut sim = SimConfig::default();
    let mut scene = SceneObjects::default();
    let mut enc = device.create_command_encoder(&Default::default());
    PresetId::SupersonicWedge
        .build()
        .apply(&mut sim, &mut fluid, &mut scene, &mut enc);
    queue.submit(std::iter::once(enc.finish()));
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    fluid.write_boundary_uniform(queue, None, None);
    fluid.write_solid_uniform(queue, 0.02, &scene.shapes, None);
    fluid.write_emitter_uniform(queue, FIXED_DT, &scene.emitters);
    fluid.write_step_uniforms(queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..12 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    fluid.schedule_stats_copy(&mut enc);
    queue.submit(std::iter::once(enc.finish()));
    fluid.begin_stats_map();
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    fluid.poll_stats(device);
    fluid
}

#[test]
fn golden_optics_and_view_matrix() {
    let (device, queue) = create_headless_device();
    let low = seed_low_mach_scene(&device, &queue);
    let mut low_renderer = renderer_for(&device, &low);
    for style in CanvasStyle::ALL {
        let panel = base_panel(0, style, 0, 0.25);
        let frame = render_frame(&device, &queue, &mut low_renderer, &low, panel);
        check_golden(
            &format!(
                "optics_low_tracer_{}",
                style.label().to_ascii_lowercase().replace(' ', "_")
            ),
            &frame.rgba,
        );
    }
    // Low-Mach diagnostic views + main-toggle matrix.
    for (view_mode, name) in [
        (1u32, "velocity"),
        (2, "pressure"),
        (3, "vorticity"),
        (4, "temperature"),
    ] {
        let panel = base_panel(view_mode, CanvasStyle::Darkroom, 0, 0.0);
        let frame = render_frame(&device, &queue, &mut low_renderer, &low, panel);
        check_golden(&format!("views_low_{name}"), &frame.rgba);
    }

    let sup = seed_supersonic_scene(&device, &queue);
    let mut sup_renderer = renderer_for(&device, &sup);
    let supers = 1u32 << 7;
    for (view_mode, name) in [
        (0u32, "tracer"),
        (1, "velocity"),
        (2, "pressure"),
        (3, "vorticity"),
        (4, "temperature"),
    ] {
        let panel = base_panel(view_mode, CanvasStyle::Darkroom, supers, 0.2);
        let frame = render_frame(&device, &queue, &mut sup_renderer, &sup, panel);
        check_golden(&format!("views_supersonic_{name}"), &frame.rgba);
    }
    // Supersonic Darkroom HDR/Bloom (half-res) + Publication light path.
    let half_hdr = base_panel(0, CanvasStyle::Darkroom, supers | (1 << 9), 0.3);
    let frame = render_frame(&device, &queue, &mut sup_renderer, &sup, half_hdr);
    check_golden("supersonic_tracer_darkroom_hdr_bloom_half", &frame.rgba);
    let publication = base_panel(0, CanvasStyle::Publication, supers, 0.3);
    let frame = render_frame(&device, &queue, &mut sup_renderer, &sup, publication);
    check_golden("supersonic_tracer_publication", &frame.rgba);
}

fn approximation_frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    single_pass: bool,
    once_per_frame: bool,
    hdr_half: bool,
    f16: bool,
) -> Vec<u8> {
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(device, dims);
    fluid.solver_mode = SolverMode::Incompressible;
    fluid.pressure_solver = PressureSolverKind::Multigrid;
    fluid.tracer_single_pass = single_pass;
    fluid.boundary = BoundaryConfig::closed();
    fluid.write_boundary_uniform(queue, None, None);
    fluid.write_solid_uniform(queue, 0.02, &[], None);
    let mut enc = device.create_command_encoder(&Default::default());
    if f16 {
        fluid.set_tracer_f16(&mut enc, true);
    }
    let color = srgb_to_oklab([0.2, 0.82, 0.75]);
    let emitter = EmitterGpu::smoke_jet([0.30, 0.50], [1.0, 0.0], 0.65, 0.045, 1.1, color);
    fluid.write_emitter_uniform_at(queue, FIXED_DT, 0.0, &[emitter]);
    fluid.write_step_uniforms(queue, FIXED_DT, 0.1, 1.0, 0.05, SourceUniform::default());
    for _frame in 0..4 {
        for s in 0..2 {
            let update_tracer = !once_per_frame || s == 1;
            fluid.encode_step_visual(&mut enc, 0.1, 1.0, false, update_tracer);
        }
    }
    queue.submit(std::iter::once(enc.finish()));
    let mut renderer = renderer_for(device, &fluid);
    let flags = (u32::from(hdr_half) << 9) | (u32::from(f16) << 10);
    let panel = base_panel(0, CanvasStyle::Darkroom, flags, 0.25);
    render_frame(device, queue, &mut renderer, &fluid, panel).rgba
}

#[test]
fn golden_approximation_switches_non_f16() {
    let (device, queue) = create_headless_device();
    for single_pass in [false, true] {
        for once_per_frame in [false, true] {
            for hdr_half in [false, true] {
                let name = format!(
                    "approx_s{}_o{}_h{}",
                    u8::from(single_pass),
                    u8::from(once_per_frame),
                    u8::from(hdr_half)
                );
                let rgba = approximation_frame(
                    &device,
                    &queue,
                    single_pass,
                    once_per_frame,
                    hdr_half,
                    false,
                );
                check_golden(&name, &rgba);
            }
        }
    }
}

#[test]
fn golden_approximation_switches_f16() {
    let (device, queue) = create_headless_device();
    if !device.features().contains(wgpu::Features::SHADER_F16) {
        crate::test_support::report_skip(
            "golden_approximation_switches_f16",
            "adapter does not expose SHADER_F16",
        );
        return;
    }
    for single_pass in [false, true] {
        for once_per_frame in [false, true] {
            for hdr_half in [false, true] {
                let name = format!(
                    "approx_f16_s{}_o{}_h{}",
                    u8::from(single_pass),
                    u8::from(once_per_frame),
                    u8::from(hdr_half)
                );
                let rgba = approximation_frame(
                    &device,
                    &queue,
                    single_pass,
                    once_per_frame,
                    hdr_half,
                    true,
                );
                check_golden(&name, &rgba);
            }
        }
    }
}
