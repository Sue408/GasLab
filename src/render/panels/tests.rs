use super::*;
use crate::fluid::fields::GridDims;
use crate::test_support::create_headless_device;

#[test]
fn panel_uniform_matches_wgsl_layout() {
    assert_eq!(std::mem::size_of::<PanelUniform>(), 80);
    assert_eq!(std::mem::align_of::<PanelUniform>(), 4);
}

#[test]
fn headless_panel_pipeline_builds_on_gpu() {
    let (device, queue) = create_headless_device();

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
    let radiance = crate::render::radiance::RadianceRenderer::new(&device, &buffers);
    let renderer = PanelRenderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        &bloom.display_bgl,
        &radiance.display_bgl,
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
        time_sec: 0.0,
        lic_strength: 0.0,
        optics_mode: 0,
    };
    renderer.write_panels(&queue, &[sample]);
}
