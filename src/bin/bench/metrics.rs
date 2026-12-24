use gaslab::config::SolverMode;
use gaslab::fluid::GpuFluid;
use gaslab::fluid::bounds::{self, GAMMA, GM1, P_MIN, RHO_MAX, RHO_MIN, VEL_MAX};
use gaslab::fluid::fields::{SimStats, TEMP_MAX};

const FULL_SOLID: f32 = 0.98;

#[derive(Debug, Clone, Default)]
pub struct CompMetrics {
    pub euler_substeps: u32,
    pub dt_sub: f32,
    pub max_wave_speed: f32,
    pub max_cfl: f32,
    pub mass: f64,
    pub total_energy: f64,
    pub rho_raw_min: f32,
    pub rho_raw_max: f32,
    pub p_raw_min: f32,
    pub p_raw_max: f32,
    pub rho_saturated_cells: usize,
    pub p_saturated_cells: usize,
    pub vel_saturated_cells: usize,
}

#[derive(Debug, Clone, Default)]
pub struct SnapshotMetrics {
    pub stats: SimStats,
    pub solid_cells: usize,
    pub fluid_cells: usize,
    pub max_cell_speed: f32,
    pub kinetic_energy: f64,
    pub tracer_mass: f64,
    pub div_max: f32,
    pub div_rms: f64,
    pub temp_saturated_cells: usize,
    pub fuel_saturated_cells: usize,
    pub smoke_saturated_cells: usize,
    pub speed_saturated_faces: usize,
    pub comp: Option<CompMetrics>,
}

fn readback_vec<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    count: usize,
) -> Vec<T> {
    let byte_len = (count * std::mem::size_of::<T>()) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench-readback-staging"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("bench-readback-encoder"),
    });
    enc.copy_buffer_to_buffer(buffer, 0, &staging, 0, byte_len);
    queue.submit(std::iter::once(enc.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        tx.send(res).expect("bench readback channel send failed");
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv()
        .expect("bench readback channel closed")
        .expect("bench readback map failed");
    let data = slice
        .get_mapped_range()
        .expect("bench readback mapped range");
    let out = bytemuck::cast_slice::<u8, T>(&data).to_vec();
    drop(data);
    staging.unmap();
    out
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = (bits >> 10) & 0x1f;
    let frac = (bits & 0x03ff) as f32;
    let mag = match exp {
        0 => frac * 2.0_f32.powi(-24),
        0x1f => {
            if frac == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + frac / 1024.0) * 2.0_f32.powi(i32::from(exp) - 15),
    };
    sign * mag
}

pub fn read_target_bgra(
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
        label: Some("bench-frame-readback"),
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
        tx.send(res).expect("bench frame readback send failed");
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv()
        .expect("bench frame readback closed")
        .expect("bench frame readback map failed");
    let data = slice.get_mapped_range().expect("bench frame mapped range");
    let mut out = Vec::with_capacity((row * height) as usize);
    for y in 0..height as usize {
        let start = y * padded_row as usize;
        out.extend_from_slice(&data[start..start + row as usize]);
    }
    drop(data);
    staging.unmap();
    out
}

pub fn read_uv(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    fluid: &GpuFluid,
) -> (Vec<f32>, Vec<f32>) {
    let dims = fluid.dims();
    let u = readback_vec::<f32>(device, queue, fluid.buffers.u.read(), dims.u_faces());
    let v = readback_vec::<f32>(device, queue, fluid.buffers.v.read(), dims.v_faces());
    (u, v)
}

fn comp_prim(u: [f32; 4]) -> [f32; 4] {
    let rho = u[0].clamp(RHO_MIN, RHO_MAX);
    let inv_r = 1.0 / rho;
    let vx = (u[1] * inv_r).clamp(-VEL_MAX, VEL_MAX);
    let vy = (u[2] * inv_r).clamp(-VEL_MAX, VEL_MAX);
    let p_hi = bounds::max_pressure_at(rho);
    let p = (GM1 * (u[3] - 0.5 * rho * (vx * vx + vy * vy))).clamp(P_MIN, p_hi);
    [rho, vx, vy, p]
}

fn read_tracer_f32(device: &wgpu::Device, queue: &wgpu::Queue, fluid: &GpuFluid) -> Vec<[f32; 4]> {
    let dims = fluid.dims();
    if fluid.tracer_f16 {
        let raw = readback_vec::<u16>(
            device,
            queue,
            fluid.buffers.tracer_f16.read(),
            dims.tracer_cells() * 4,
        );
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                [
                    f16_to_f32(c[0]),
                    f16_to_f32(c[1]),
                    f16_to_f32(c[2]),
                    f16_to_f32(c[3]),
                ]
            })
            .collect()
    } else {
        readback_vec::<[f32; 4]>(
            device,
            queue,
            fluid.buffers.tracer.read(),
            dims.tracer_cells(),
        )
    }
}

pub fn snapshot(device: &wgpu::Device, queue: &wgpu::Queue, fluid: &GpuFluid) -> SnapshotMetrics {
    let dims = fluid.dims();
    let n = dims.vel_n as usize;
    let dx = dims.dx();
    let stats = fluid.cached_stats();
    let solid = readback_vec::<f32>(
        device,
        queue,
        &fluid.buffers.solid_fraction,
        dims.vel_cells(),
    );
    let solid_cells = solid.iter().filter(|&&s| s >= FULL_SOLID).count();

    let mut out = SnapshotMetrics {
        stats,
        solid_cells,
        fluid_cells: dims.vel_cells().saturating_sub(solid_cells),
        ..Default::default()
    };

    match fluid.solver_mode {
        SolverMode::Incompressible => {
            let u = readback_vec::<f32>(device, queue, fluid.buffers.u.read(), dims.u_faces());
            let v = readback_vec::<f32>(device, queue, fluid.buffers.v.read(), dims.v_faces());
            let temp = readback_vec::<[f32; 4]>(
                device,
                queue,
                fluid.buffers.temperature.read(),
                dims.vel_cells(),
            );
            let tracer = read_tracer_f32(device, queue, fluid);

            out.speed_saturated_faces = u
                .iter()
                .chain(v.iter())
                .filter(|&&x| x.abs() >= 11.999)
                .count();

            let mut div_max = 0.0_f32;
            let mut div_sum_sq = 0.0_f64;
            let mut max_speed = 0.0_f32;
            let mut kinetic = 0.0_f64;
            let mut fluid_cells = 0usize;

            for j in 0..n {
                for i in 0..n {
                    let idx = j * n + i;
                    if solid[idx] >= FULL_SOLID {
                        continue;
                    }
                    fluid_cells += 1;
                    let uc = 0.5 * (u[j * (n + 1) + i] + u[j * (n + 1) + i + 1]);
                    let vc = 0.5 * (v[j * n + i] + v[(j + 1) * n + i]);
                    let speed = (uc * uc + vc * vc).sqrt();
                    max_speed = max_speed.max(speed);
                    kinetic += 0.5 * f64::from(uc * uc + vc * vc) * f64::from(dx) * f64::from(dx);
                    let d = ((u[j * (n + 1) + i + 1] - u[j * (n + 1) + i])
                        + (v[(j + 1) * n + i] - v[j * n + i]))
                        / dx;
                    // Raw post-step velocity divergence. For combustion cases this includes the
                    // intended Low-Mach expansion source 2.6*burn_rate; compare only non-burning cases directly.
                    div_max = div_max.max(d.abs());
                    div_sum_sq += f64::from(d) * f64::from(d);
                    let tp = temp[idx];
                    if tp[0].abs() >= TEMP_MAX - 1e-4 {
                        out.temp_saturated_cells += 1;
                    }
                    if tp[1] >= 1.5 - 1e-4 {
                        out.fuel_saturated_cells += 1;
                    }
                }
            }
            if fluid_cells > 0 {
                out.fluid_cells = fluid_cells;
            }
            out.max_cell_speed = max_speed;
            out.kinetic_energy = kinetic;
            out.div_max = div_max;
            out.div_rms = (div_sum_sq / fluid_cells.max(1) as f64).sqrt();

            let t_dx = 1.0 / dims.tracer_n as f64;
            let cell_area = t_dx * t_dx;
            let mut tracer_mass = 0.0_f64;
            for p in &tracer {
                let smoke = p[3];
                if smoke.is_finite() {
                    tracer_mass += f64::from(smoke) * cell_area;
                    if smoke >= 1.5 - 1e-4 {
                        out.smoke_saturated_cells += 1;
                    }
                }
            }
            out.tracer_mass = tracer_mass;
        }
        SolverMode::Compressible => {
            let conserved_padded = readback_vec::<[f32; 4]>(
                device,
                queue,
                fluid
                    .compressible_conserved()
                    .expect("compressible solver must expose conserved buffer"),
                fluid.compressible_total_cells(),
            );
            let conserved = fluid.unpack_compressible_visible(&conserved_padded);
            let (substeps, dt_sub) = fluid
                .compressible_schedule()
                .expect("compressible schedule must be available");
            let mut cm = CompMetrics {
                euler_substeps: substeps,
                dt_sub,
                rho_raw_min: f32::INFINITY,
                rho_raw_max: f32::NEG_INFINITY,
                p_raw_min: f32::INFINITY,
                p_raw_max: f32::NEG_INFINITY,
                ..Default::default()
            };
            let mut max_wave = 0.0_f32;
            let mut mass = 0.0_f64;
            let mut energy = 0.0_f64;
            for (idx, u) in conserved.iter().enumerate() {
                if solid.get(idx).copied().unwrap_or(0.0) >= FULL_SOLID {
                    continue;
                }
                let raw_rho = u[0];
                let inv_r = if raw_rho.abs() > 1e-12 {
                    1.0 / raw_rho
                } else {
                    0.0
                };
                let raw_vx = u[1] * inv_r;
                let raw_vy = u[2] * inv_r;
                let raw_p = GM1 * (u[3] - 0.5 * raw_rho * (raw_vx * raw_vx + raw_vy * raw_vy));
                if raw_rho.is_finite() {
                    cm.rho_raw_min = cm.rho_raw_min.min(raw_rho);
                    cm.rho_raw_max = cm.rho_raw_max.max(raw_rho);
                }
                if raw_p.is_finite() {
                    cm.p_raw_min = cm.p_raw_min.min(raw_p);
                    cm.p_raw_max = cm.p_raw_max.max(raw_p);
                }
                if !raw_rho.is_finite() || raw_rho <= RHO_MIN + 1e-4 || raw_rho >= RHO_MAX - 1e-4 {
                    cm.rho_saturated_cells += 1;
                }
                let raw_p_hi = bounds::max_pressure_at(raw_rho);
                if !raw_p.is_finite() || raw_p <= P_MIN + 1e-4 || raw_p >= raw_p_hi - 1e-4 {
                    cm.p_saturated_cells += 1;
                }
                if !raw_vx.is_finite()
                    || !raw_vy.is_finite()
                    || raw_vx.abs() >= VEL_MAX - 1e-3
                    || raw_vy.abs() >= VEL_MAX - 1e-3
                {
                    cm.vel_saturated_cells += 1;
                }
                if raw_rho.is_finite() {
                    mass += f64::from(raw_rho) * f64::from(dx) * f64::from(dx);
                }
                if u[3].is_finite() {
                    energy += f64::from(u[3]) * f64::from(dx) * f64::from(dx);
                }
                let w = comp_prim(*u);
                let c = (GAMMA * w[3] / w[0]).max(0.0).sqrt();
                max_wave = max_wave.max(w[1].abs().max(w[2].abs()) + c);
            }
            cm.max_wave_speed = max_wave;
            cm.max_cfl = max_wave * dt_sub / dx;
            cm.mass = mass;
            cm.total_energy = energy;
            if !cm.rho_raw_min.is_finite() {
                cm.rho_raw_min = f32::NAN;
                cm.rho_raw_max = f32::NAN;
            }
            if !cm.p_raw_min.is_finite() {
                cm.p_raw_min = f32::NAN;
                cm.p_raw_max = f32::NAN;
            }
            out.max_cell_speed = max_wave;
            let tracer = read_tracer_f32(device, queue, fluid);
            let t_dx = 1.0 / dims.tracer_n as f64;
            let cell_area = t_dx * t_dx;
            out.tracer_mass = tracer
                .iter()
                .filter(|p| p[3].is_finite())
                .map(|p| f64::from(p[3]) * cell_area)
                .sum();
            out.comp = Some(cm);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use gaslab::fluid::bounds;
    use gaslab::fluid::fields::GridDims;

    fn headless_device() -> (wgpu::Device, wgpu::Queue) {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("bench metrics test requires a GPU adapter");
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("bench-metrics-test-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .expect("bench metrics test device creation failed")
    }

    #[test]
    fn compressible_snapshot_reads_visible_slice_from_padded_conserved_buffer() {
        let (device, queue) = headless_device();
        let dims = GridDims::new(64, 64);
        let mut fluid = GpuFluid::new(&device, dims);
        fluid.solver_mode = SolverMode::Compressible;

        let n = dims.vel_n as usize;
        let dx = dims.dx();
        let cell_area = f64::from(dx) * f64::from(dx);
        let mut visible = vec![[bounds::RHO_AMB, 0.0, 0.0, bounds::E_AMB]; n * n];
        let rho = 2.0_f32;
        let vx = 1.0_f32;
        let p = bounds::P_AMB;
        let e = p / bounds::GM1 + 0.5 * rho * vx * vx;
        visible[0] = [rho, rho * vx, 0.0, e];
        // A visible solid mask cell with out-of-range-looking density must be skipped, not counted
        // against the first n*n cells of the padded buffer.
        visible[1] = [6.0, 0.0, 0.0, bounds::E_AMB];
        let mut solid = vec![0.0_f32; n * n];
        solid[1] = 1.0;
        queue.write_buffer(
            &fluid.buffers.solid_fraction,
            0,
            bytemuck::cast_slice(&solid),
        );
        let padded = fluid.pack_compressible_conserved(&visible);
        let buf = fluid
            .compressible_conserved()
            .expect("compressible conserved buffer");
        queue.write_buffer(buf, 0, bytemuck::cast_slice(&padded));

        let m = snapshot(&device, &queue, &fluid);
        let cm = m.comp.expect("compressible metrics");

        let expected_mass =
            ((n * n - 2) as f64 * f64::from(bounds::RHO_AMB) + f64::from(rho)) * cell_area;
        let expected_energy =
            ((n * n - 2) as f64 * f64::from(bounds::E_AMB) + f64::from(e)) * cell_area;
        assert!(
            (cm.mass - expected_mass).abs() <= expected_mass * 1e-5,
            "mass={} expected={expected_mass}",
            cm.mass
        );
        assert!(
            (cm.total_energy - expected_energy).abs() <= expected_energy * 1e-5,
            "energy={} expected={expected_energy}",
            cm.total_energy
        );
        let c = (bounds::GAMMA * p / rho).sqrt();
        let expected_wave = (vx + c).max(1.0);
        assert!(
            (cm.max_wave_speed - expected_wave).abs() < 1e-3,
            "max_wave_speed={} expected={expected_wave}",
            cm.max_wave_speed
        );
        assert!(cm.max_cfl <= bounds::CFL_MAX + 1e-4);
        assert_eq!(cm.rho_saturated_cells, 0);
        assert_eq!(cm.p_saturated_cells, 0);
        assert_eq!(cm.vel_saturated_cells, 0);
    }
}
