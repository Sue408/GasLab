//! Field upload/readback helpers shared by validation cases and tests.

use bytemuck::Pod;

use crate::fluid::{GpuFluid, fields::GridDims, solid::ShapeGpu};

pub fn wait(device: &wgpu::Device) {
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
}

pub fn read_vec<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    count: usize,
) -> Vec<T> {
    let byte_len = (count * std::mem::size_of::<T>()) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("validation-readback-staging"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("validation-readback-encoder"),
    });
    enc.copy_buffer_to_buffer(buffer, 0, &staging, 0, byte_len);
    queue.submit(std::iter::once(enc.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        tx.send(res)
            .expect("validation readback channel send failed");
    });
    wait(device);
    rx.recv()
        .expect("validation readback channel closed")
        .expect("validation readback map failed");
    let data = slice.get_mapped_range().expect("validation readback range");
    let out = bytemuck::cast_slice::<u8, T>(&data).to_vec();
    drop(data);
    staging.unmap();
    out
}

pub fn upload<T: Pod>(queue: &wgpu::Queue, buffer: &wgpu::Buffer, data: &[T]) {
    queue.write_buffer(buffer, 0, bytemuck::cast_slice(data));
}

pub fn reset_fluid(device: &wgpu::Device, queue: &wgpu::Queue, fluid: &mut GpuFluid) {
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.reset(&mut enc);
    queue.submit(std::iter::once(enc.finish()));
    wait(device);
}

/// Runs `steps` encode callbacks, splitting submissions so a long GPU run does not form one huge command buffer.
pub fn run_steps<F>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    fluid: &mut GpuFluid,
    steps: u32,
    mut encode_one: F,
) where
    F: FnMut(&mut GpuFluid, &mut wgpu::CommandEncoder),
{
    const CHUNK: u32 = 32;
    let mut done = 0u32;
    while done < steps {
        let end = (done + CHUNK).min(steps);
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in done..end {
            encode_one(fluid, &mut enc);
        }
        queue.submit(std::iter::once(enc.finish()));
        done = end;
    }
    wait(device);
}

pub fn read_u(device: &wgpu::Device, queue: &wgpu::Queue, fluid: &GpuFluid) -> Vec<f32> {
    let dims = fluid.dims();
    read_vec(device, queue, fluid.buffers.u.read(), dims.u_faces())
}

pub fn read_v(device: &wgpu::Device, queue: &wgpu::Queue, fluid: &GpuFluid) -> Vec<f32> {
    let dims = fluid.dims();
    read_vec(device, queue, fluid.buffers.v.read(), dims.v_faces())
}

pub fn read_temperature(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    fluid: &GpuFluid,
) -> Vec<[f32; 4]> {
    let dims = fluid.dims();
    read_vec(
        device,
        queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    )
}

pub fn read_tracer(device: &wgpu::Device, queue: &wgpu::Queue, fluid: &GpuFluid) -> Vec<[f32; 4]> {
    let dims = fluid.dims();
    read_vec(
        device,
        queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    )
}

pub fn read_pressure(device: &wgpu::Device, queue: &wgpu::Queue, fluid: &GpuFluid) -> Vec<f32> {
    let dims = fluid.dims();
    read_vec(device, queue, &fluid.buffers.p, dims.vel_cells())
}

pub fn read_conserved(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    fluid: &GpuFluid,
) -> Vec<[f32; 4]> {
    let buffer = fluid
        .compressible_conserved()
        .expect("compressible solver must expose its conserved buffer");
    let padded: Vec<[f32; 4]> = read_vec(device, queue, buffer, fluid.compressible_total_cells());
    fluid.unpack_compressible_visible(&padded)
}

pub fn read_compressible_species(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    fluid: &GpuFluid,
) -> Vec<[f32; 2]> {
    let buffer = fluid
        .compressible_species()
        .expect("compressible solver must expose species buffer");
    let padded: Vec<[f32; 2]> = read_vec(device, queue, buffer, fluid.compressible_total_cells());
    fluid.unpack_compressible_visible(&padded)
}

pub fn solid_fraction_cpu(shapes: &[ShapeGpu], dims: GridDims) -> Vec<f32> {
    let n = dims.vel_n as usize;
    let dx = dims.dx();
    let half_band = 0.65 * dx;
    let mut out = vec![0.0_f32; dims.vel_cells()];
    if shapes.is_empty() {
        return out;
    }
    for j in 0..n {
        for i in 0..n {
            let p = [(i as f32 + 0.5) * dx, (j as f32 + 0.5) * dx];
            let mut min_d = f32::INFINITY;
            for &shape in shapes {
                min_d = min_d.min(shape.signed_distance(p));
            }
            out[j * n + i] = (0.5 - min_d / (2.0 * half_band)).clamp(0.0, 1.0);
        }
    }
    out
}
