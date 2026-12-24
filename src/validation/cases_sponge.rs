//! Far-field sponge outflow incident-shock reflection validation.

use crate::config::{FIXED_DT, SolverMode};
use crate::fluid::GpuFluid;
use crate::fluid::boundary::{BoundaryConfig, BoundaryEdge, BoundaryKind};
use crate::fluid::fields::{GridDims, SourceUniform};

use super::fields::{read_pressure, wait};

pub const SPONGE_GRID: u32 = 128;
pub const SPONGE_BLAST_X: f64 = 0.68;
pub const SPONGE_MEASURE_X0: usize = 75;
pub const SPONGE_MEASURE_X1: usize = 98;
pub const SPONGE_IDLE_TIME: f64 = 0.40;

#[derive(Debug, Clone)]
pub struct SpongeResult {
    pub n: u32,
    pub idle_steps: u32,
    pub wall_peak_pos: f32,
    pub wall_peak_abs: f32,
    pub sponge_peak_pos: f32,
    pub sponge_peak_abs: f32,
    /// Sponge reflected peak relative to closed-wall total reflection (1.0 = full wall reflection).
    pub relative_reflection: f64,
}

pub fn run_sponge_reflection(device: &wgpu::Device, queue: &wgpu::Queue, n: u32) -> SpongeResult {
    let dims = GridDims::new(n, n);
    let nu = n as usize;
    let run_blast = |right_open: bool| -> (u32, f32, f32) {
        let mut fluid = GpuFluid::new(device, dims);
        fluid.solver_mode = SolverMode::Compressible;
        let mut boundary = BoundaryConfig::closed();
        if right_open {
            boundary.paint_span(BoundaryEdge::Right, 0, 64, BoundaryKind::Outflow, 0.0, None);
        }
        fluid.boundary = boundary;
        fluid.write_boundary_uniform(queue, None, None);
        fluid.write_solid_uniform(queue, FIXED_DT, 0.02, &[], None);

        let blast = SourceUniform {
            pos_uv: [SPONGE_BLAST_X as f32, 1.0],
            prev_uv: [SPONGE_BLAST_X as f32, 0.0],
            delta_uv: [0.0, 0.0],
            radius_uv: 0.055,
            strength: 2.4,
            mode: 4,
            dt: FIXED_DT,
            ..Default::default()
        };
        fluid.write_step_uniforms(queue, FIXED_DT, 0.0, 0.0, 0.0, blast);
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..5 {
            fluid.encode_step(&mut enc, 0.0, 0.0, true);
        }
        queue.submit(std::iter::once(enc.finish()));
        wait(device);

        let outer_dt = f64::from(fluid.step_dt());
        let idle_steps = ((SPONGE_IDLE_TIME / outer_dt).round() as u32).max(1);
        fluid.write_step_uniforms(queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..idle_steps {
            fluid.encode_step(&mut enc, 0.0, 0.0, false);
        }
        queue.submit(std::iter::once(enc.finish()));
        wait(device);

        let p = read_pressure(device, queue, &fluid);
        let row = nu / 2;
        let mut peak_pos = 0.0_f32;
        let mut peak_abs = 0.0_f32;
        for i in ((nu * SPONGE_MEASURE_X0) / 100)..((nu * SPONGE_MEASURE_X1) / 100) {
            let v = p[row * nu + i];
            peak_pos = peak_pos.max(v);
            peak_abs = peak_abs.max(v.abs());
        }
        (idle_steps, peak_pos, peak_abs)
    };

    let (idle_steps, wall_peak_pos, wall_peak_abs) = run_blast(false);
    let (_, sponge_peak_pos, sponge_peak_abs) = run_blast(true);
    SpongeResult {
        n,
        idle_steps,
        wall_peak_pos,
        wall_peak_abs,
        sponge_peak_pos,
        sponge_peak_abs,
        relative_reflection: f64::from(sponge_peak_abs) / f64::from(wall_peak_abs.max(1e-12)),
    }
}
