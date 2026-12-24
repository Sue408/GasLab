use super::boundary::BoundaryConfig;
use super::bounds;
use super::tests::{create_headless_device, readback_vec};
use super::{GpuFluid, compressible::euler_cfl_schedule};
use crate::config::{FIXED_DT, SolverMode};
use crate::fluid::fields::{GridDims, SimStats, SourceUniform};

fn setup_compressible_with(boundary: BoundaryConfig) -> (wgpu::Device, wgpu::Queue, GpuFluid) {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.solver_mode = SolverMode::Compressible;
    fluid.boundary = boundary;
    fluid.write_boundary_uniform(&queue, None, None);
    fluid.write_solid_uniform(&queue, FIXED_DT, 0.02, &[], None);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.reset(&mut enc);
    queue.submit(std::iter::once(enc.finish()));
    fluid.write_boundary_uniform(&queue, None, None);
    (device, queue, fluid)
}

fn setup_compressible() -> (wgpu::Device, wgpu::Queue, GpuFluid) {
    setup_compressible_with(BoundaryConfig::closed())
}

fn read_stats(device: &wgpu::Device, queue: &wgpu::Queue, fluid: &GpuFluid) -> SimStats {
    readback_vec::<SimStats>(device, queue, &fluid.buffers.stats, 1)[0]
}

#[test]
fn euler_schedule_respects_bound_cfl_across_grids() {
    let capped_c =
        (bounds::GAMMA * bounds::max_pressure_at(bounds::RHO_MIN) / bounds::RHO_MIN).sqrt();
    assert!(capped_c <= bounds::MAX_SOUND_SPEED + 1e-4);
    for n in [64, 128, 256, 512, 1024, 2048] {
        let (substeps, dt_sub) = euler_cfl_schedule(n);
        let dx = 1.0 / n as f32;
        let cfl = bounds::MAX_WAVE_SPEED * dt_sub / dx;
        assert!(
            cfl <= bounds::CFL_MAX + 1e-4,
            "n={n} max_CFL={cfl} exceeds {}",
            bounds::CFL_MAX
        );
        assert!(
            substeps % 2 == 0,
            "validation parity requires even substeps"
        );
        assert!(substeps as f32 * dt_sub > 0.0);
    }
}

#[test]
fn pressure_and_density_clamps_are_counted_and_field_stays_bounded() {
    let (device, queue, mut fluid) = setup_compressible();
    let src = SourceUniform {
        pos_uv: [0.5, 0.5],
        prev_uv: [0.5, 0.5],
        radius_uv: 0.20,
        strength: 600.0,
        mode: 4,
        dt: FIXED_DT,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, src);
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..3 {
        fluid.encode_step(&mut enc, 0.0, 0.0, true);
    }
    queue.submit(std::iter::once(enc.finish()));

    let stats: Vec<SimStats> = readback_vec(&device, &queue, &fluid.buffers.stats, 1);
    assert!(stats[0].euler_pressure_clamps > 0.0, "{:?}", stats[0]);
    assert!(stats[0].euler_rho_clamps > 0.0, "{:?}", stats[0]);

    let padded: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid
            .compressible_conserved()
            .expect("compressed conserved"),
        fluid.compressible_total_cells(),
    );
    let visible = fluid.unpack_compressible_visible(&padded);
    for u in visible {
        assert!(u.iter().all(|v| v.is_finite()));
        let rho = u[0];
        let vx = u[1] / rho;
        let vy = u[2] / rho;
        let p = bounds::GM1 * (u[3] - 0.5 * rho * (vx * vx + vy * vy));
        assert!((bounds::RHO_MIN - 1e-4..=bounds::RHO_MAX + 1e-4).contains(&rho));
        assert!(vx.abs() <= bounds::VEL_MAX + 1e-4 && vy.abs() <= bounds::VEL_MAX + 1e-4);
        assert!(p >= bounds::P_MIN - 1e-4);
        assert!(p <= bounds::max_pressure_at(rho) + 1e-3);
    }
}

#[test]
fn velocity_clamps_are_counted() {
    let (device, queue, mut fluid) = setup_compressible();
    let src = SourceUniform {
        pos_uv: [0.5, 0.5],
        prev_uv: [0.5, 0.5],
        delta_uv: [1.0, 0.0],
        radius_uv: 0.20,
        strength: 1.0,
        mode: 3,
        dt: FIXED_DT,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, src);
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..3 {
        fluid.encode_step(&mut enc, 0.0, 0.0, true);
    }
    queue.submit(std::iter::once(enc.finish()));

    let stats: Vec<SimStats> = readback_vec(&device, &queue, &fluid.buffers.stats, 1);
    assert!(stats[0].euler_velocity_clamps > 0.0, "{:?}", stats[0]);
}

#[test]
fn exact_bound_state_does_not_spuriously_count_or_double_count() {
    let (device, queue, mut fluid) = setup_compressible();
    let dims = GridDims::new(64, 64);
    let n = dims.vel_n as usize;
    let rho = bounds::RHO_MIN;
    let p = bounds::max_pressure_at(rho);
    let e = p / bounds::GM1;
    let visible = vec![[rho, 0.0, 0.0, e]; n * n];
    let packed = fluid.pack_compressible_conserved(&visible);
    let buf = fluid
        .compressible_conserved()
        .expect("compressible conserved buffer");
    queue.write_buffer(buf, 0, bytemuck::cast_slice(&packed));
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, false);
    queue.submit(std::iter::once(enc.finish()));
    let st = read_stats(&device, &queue, &fluid);
    assert_eq!(st.euler_rho_clamps, 0.0, "{st:?}");
    assert_eq!(st.euler_pressure_clamps, 0.0, "{st:?}");
    assert_eq!(st.euler_velocity_clamps, 0.0, "{st:?}");
}

#[test]
fn velocity_only_clamp_is_not_counted_as_pressure_clamp() {
    let (device, queue, mut fluid) = setup_compressible();
    let dims = GridDims::new(64, 64);
    let n = dims.vel_n as usize;
    // rho=1, rho*u=5, E=11: raw p would be negative, but after clamping u to 4 the repaired p=1.2.
    let visible = vec![[1.0, 5.0, 0.0, 11.0]; n * n];
    let packed = fluid.pack_compressible_conserved(&visible);
    let buf = fluid
        .compressible_conserved()
        .expect("compressible conserved buffer");
    queue.write_buffer(buf, 0, bytemuck::cast_slice(&packed));
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, false);
    queue.submit(std::iter::once(enc.finish()));
    let st = read_stats(&device, &queue, &fluid);
    assert!(st.euler_velocity_clamps > 0.0, "{st:?}");
    assert_eq!(st.euler_pressure_clamps, 0.0, "{st:?}");
    assert_eq!(st.euler_rho_clamps, 0.0, "{st:?}");
}

#[test]
fn high_throttle_plenum_density_cap_is_counted() {
    let (device, queue, mut fluid) = setup_compressible_with(BoundaryConfig::wind_tunnel(2.5));
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, false);
    queue.submit(std::iter::once(enc.finish()));
    let st = read_stats(&device, &queue, &fluid);
    assert!(st.euler_rho_clamps > 0.0, "{st:?}");
}
