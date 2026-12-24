use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

use bytemuck::{Pod, Zeroable};

use crate::fluid::fields::FluidBuffers;
use crate::fluid::pipelines::{
    buf_entry, make_bg, make_bgl, make_compute, make_pl, storage_entry, uniform_entry,
};
use crate::fluid::solid::{MAX_SOLID_SHAPES, SOLID_SDF_WGSL};

const MAP_PENDING: u8 = 0;
const MAP_OK: u8 = 1;
const MAP_ERR: u8 = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
pub struct ForceParamsUniform {
    pub vel_n: u32,
    pub shape_count: u32,
    pub dx: f32,
    pub viscosity: f32,
}

/// Raw GPU surface-integrated aerodynamic load per solid shape (simulation units).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
pub struct SolidForceGpu {
    /// Net force in +x (UV right) direction.
    pub fx: f32,
    /// Net force in +y (UV down; upward Lift = -fy for horizontal flow).
    pub fy: f32,
    /// Pitching torque about centroid (positive = nose-up for Left->Right flow).
    pub torque: f32,
    /// Characteristic chord / diameter in normalized [0, 1] domain units.
    pub ref_len: f32,
}

enum ReadbackState {
    Idle,
    Copied,
    Mapping(Arc<AtomicU8>),
}

/// Non-blocking GPU aerodynamic force/torque integrator & async staging readback.
pub struct ForceBalance {
    params_buf: wgpu::Buffer,
    forces_buf: wgpu::Buffer,
    staging: wgpu::Buffer,
    pipe: wgpu::ComputePipeline,
    bgs: [wgpu::BindGroup; 2],
    state: ReadbackState,
    pub cached: [SolidForceGpu; MAX_SOLID_SHAPES],
}

impl ForceBalance {
    pub fn new(
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        solid_uniform_buf: &wgpu::Buffer,
    ) -> Self {
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("force-params-uniform"),
            size: std::mem::size_of::<ForceParamsUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let byte_size = (MAX_SOLID_SHAPES * std::mem::size_of::<SolidForceGpu>()) as u64;
        let forces_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("solid-forces-storage"),
            size: byte_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("solid-forces-staging"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let src = format!("{SOLID_SDF_WGSL}\n{}", include_str!("shaders/forces.wgsl"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("solid-forces-shader"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });

        let bgl = make_bgl(
            device,
            "solid-forces-bgl",
            &[
                uniform_entry(0),
                uniform_entry(1),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
            ],
        );
        let pl = make_pl(device, "solid-forces-pl", &[Some(&bgl)]);
        let pipe = make_compute(device, "solid-forces", &pl, &module, "compute_solid_forces");

        let u_pair = [&buffers.u.a, &buffers.u.b];
        let v_pair = [&buffers.v.a, &buffers.v.b];
        let bgs = std::array::from_fn(|vs| {
            make_bg(
                device,
                "solid-forces-bg",
                &bgl,
                &[
                    buf_entry(0, &params_buf),
                    buf_entry(1, solid_uniform_buf),
                    buf_entry(2, &buffers.p),
                    buf_entry(3, u_pair[vs]),
                    buf_entry(4, v_pair[vs]),
                    buf_entry(5, &buffers.solid_fraction),
                    buf_entry(6, &forces_buf),
                ],
            )
        });

        Self {
            params_buf,
            forces_buf,
            staging,
            pipe,
            bgs,
            state: ReadbackState::Idle,
            cached: [SolidForceGpu::default(); MAX_SOLID_SHAPES],
        }
    }

    pub fn write_params(
        &self,
        queue: &wgpu::Queue,
        vel_n: u32,
        shape_count: u32,
        dx: f32,
        viscosity: f32,
    ) {
        let params = ForceParamsUniform {
            vel_n,
            shape_count: shape_count.min(MAX_SOLID_SHAPES as u32),
            dx,
            viscosity,
        };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, vel_swap: usize, shape_count: u32) {
        if shape_count == 0 {
            return;
        }
        let n = shape_count.min(MAX_SOLID_SHAPES as u32);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("solid-forces-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipe);
        pass.set_bind_group(0, &self.bgs[vel_swap], &[]);
        pass.dispatch_workgroups(n, 1, 1);
    }

    pub fn schedule_copy(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if matches!(self.state, ReadbackState::Idle | ReadbackState::Copied) {
            let byte_size = (MAX_SOLID_SHAPES * std::mem::size_of::<SolidForceGpu>()) as u64;
            encoder.copy_buffer_to_buffer(&self.forces_buf, 0, &self.staging, 0, byte_size);
            self.state = ReadbackState::Copied;
        }
    }

    pub fn begin_map(&mut self) {
        if matches!(self.state, ReadbackState::Copied) {
            let status = Arc::new(AtomicU8::new(MAP_PENDING));
            let flag = status.clone();
            self.staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    flag.store(
                        if res.is_ok() { MAP_OK } else { MAP_ERR },
                        Ordering::Release,
                    );
                });
            self.state = ReadbackState::Mapping(status);
        }
    }

    pub fn poll(&mut self, device: &wgpu::Device) {
        let _ = device.poll(wgpu::PollType::Poll);
        let status = match &self.state {
            ReadbackState::Mapping(status) => status.load(Ordering::Acquire),
            _ => MAP_PENDING,
        };
        match status {
            MAP_OK => {
                {
                    let view = self
                        .staging
                        .slice(..)
                        .get_mapped_range()
                        .expect("failed to map solid forces staging range");
                    let slice: &[SolidForceGpu] = bytemuck::cast_slice(&view);
                    self.cached.copy_from_slice(slice);
                }
                self.staging.unmap();
                self.state = ReadbackState::Idle;
            }
            MAP_ERR => {
                self.state = ReadbackState::Idle;
                panic!("SolidForceGpu staging map_async failed");
            }
            MAP_PENDING => {}
            _ => unreachable!(),
        }
    }

    pub fn clear_cached(&mut self) {
        self.cached = [SolidForceGpu::default(); MAX_SOLID_SHAPES];
    }
}

#[cfg(test)]
mod tests {
    use crate::config::{FIXED_DT, SimConfig, SolverMode};
    use crate::fluid::GpuFluid;
    use crate::fluid::boundary::BoundaryConfig;
    use crate::fluid::fields::{GridDims, SourceUniform};
    use crate::fluid::solid::ShapeGpu;
    use crate::presets::PresetId;
    use crate::scales::compute_aero_forces;
    use crate::scene::SceneObjects;
    use crate::test_support::create_headless_device;

    #[test]
    fn supersonic_wedge_has_positive_wave_drag_and_symmetric_zero_lift() {
        let (device, queue) = create_headless_device();
        let dims = GridDims::new(64, 64);
        let mut fluid = GpuFluid::new(&device, dims);
        let mut sim = SimConfig::default();
        let mut scene = SceneObjects::default();

        let mut enc = device.create_command_encoder(&Default::default());
        PresetId::SupersonicWedge
            .build()
            .apply(&mut sim, &mut fluid, &mut scene, &mut enc);
        queue.submit(std::iter::once(enc.finish()));
        fluid.write_boundary_uniform(&queue, None, None);
        fluid.write_solid_uniform(&queue, FIXED_DT, 1e-4, &scene.shapes, None);
        fluid.write_emitter_uniform(&queue, FIXED_DT, &scene.emitters);
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());

        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..80 {
            fluid.encode_step(&mut enc, 0.0, 0.0, false);
        }
        fluid.schedule_stats_copy(&mut enc);
        queue.submit(std::iter::once(enc.finish()));
        fluid.begin_stats_map();
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        fluid.poll_stats(&device);

        let raw = fluid.cached_solid_force(0).expect("wedge force");
        let aero = compute_aero_forces(
            raw,
            SolverMode::Compressible,
            &scene,
            fluid.cached_stats(),
            1.0,
        );
        assert!(
            aero.drag_nm > 1500.0 && aero.drag_nm.is_finite(),
            "Mach 2.0 wedge must experience strong positive wave drag: {aero:?}"
        );
        assert!(
            aero.lift_nm.abs() < aero.drag_nm * 0.05,
            "symmetric 0-deg wedge must have near-zero net lift: lift={:.1}, drag={:.1}",
            aero.lift_nm,
            aero.drag_nm
        );
        let cd = aero.cd.expect("drag coefficient");
        assert!(
            cd > 0.05 && cd < 1.5,
            "wedge wave-drag coefficient out of physical range: cd={cd:.3}"
        );
    }

    #[test]
    fn supersonic_airfoil_at_positive_aoa_generates_positive_lift_and_drag() {
        let (device, queue) = create_headless_device();
        let dims = GridDims::new(64, 64);
        let mut fluid = GpuFluid::new(&device, dims);
        let mut sim = SimConfig::default();
        let mut scene = SceneObjects::default();

        let mut enc = device.create_command_encoder(&Default::default());
        PresetId::SupersonicAirfoil
            .build()
            .apply(&mut sim, &mut fluid, &mut scene, &mut enc);
        queue.submit(std::iter::once(enc.finish()));
        fluid.write_boundary_uniform(&queue, None, None);
        fluid.write_solid_uniform(&queue, FIXED_DT, 1e-4, &scene.shapes, None);
        fluid.write_emitter_uniform(&queue, FIXED_DT, &scene.emitters);
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());

        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..80 {
            fluid.encode_step(&mut enc, 0.0, 0.0, false);
        }
        fluid.schedule_stats_copy(&mut enc);
        queue.submit(std::iter::once(enc.finish()));
        fluid.begin_stats_map();
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        fluid.poll_stats(&device);

        let raw = fluid.cached_solid_force(0).expect("airfoil force");
        let aero = compute_aero_forces(
            raw,
            SolverMode::Compressible,
            &scene,
            fluid.cached_stats(),
            1.0,
        );
        assert!(
            aero.lift_nm > 1000.0 && aero.drag_nm > 200.0,
            "Mach 1.65 airfoil at +8 deg must generate positive lift and drag: {aero:?}"
        );
        let cl = aero.cl.expect("lift coefficient");
        let ld = aero.l_over_d.expect("L/D ratio");
        assert!(
            cl > 0.15 && ld > 1.5,
            "supersonic airfoil aerodynamics out of range: cl={cl:.3}, L/D={ld:.2}, aero={aero:?}"
        );
    }

    #[test]
    fn low_mach_cylinder_in_wind_tunnel_experiences_positive_drag_and_symmetric_lift() {
        let (device, queue) = create_headless_device();
        let dims = GridDims::new(64, 64);
        let mut fluid = GpuFluid::new(&device, dims);
        fluid.solver_mode = SolverMode::Incompressible;
        fluid.viscosity = 0.001;
        fluid.boundary = BoundaryConfig::wind_tunnel(1.0);
        fluid.write_boundary_uniform(&queue, None, None);

        let scene = SceneObjects {
            boundary: fluid.boundary.clone(),
            shapes: vec![ShapeGpu::circle(0.38, 0.50, 0.08)],
            ..Default::default()
        };

        fluid.write_solid_uniform(&queue, FIXED_DT, 1e-4, &scene.shapes, None);
        fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());

        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..45 {
            fluid.encode_step(&mut enc, 0.0, 0.0, false);
        }
        fluid.schedule_stats_copy(&mut enc);
        queue.submit(std::iter::once(enc.finish()));
        fluid.begin_stats_map();
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        fluid.poll_stats(&device);

        let raw = fluid.cached_solid_force(0).expect("cylinder force");
        let aero = compute_aero_forces(
            raw,
            SolverMode::Incompressible,
            &scene,
            fluid.cached_stats(),
            1.0,
        );
        assert!(
            aero.drag_nm > 0.02 && aero.drag_nm.is_finite(),
            "Low-Mach cylinder in wind tunnel must experience positive drag: {aero:?}"
        );
        assert!(
            aero.lift_nm.abs() < aero.drag_nm * 0.15,
            "symmetric cylinder early wake must have near-zero lift: lift={:.4}, drag={:.4}",
            aero.lift_nm,
            aero.drag_nm
        );
    }
}
