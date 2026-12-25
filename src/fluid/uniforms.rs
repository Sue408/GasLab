use crate::config::SolverMode;
use crate::fluid::boundary::{BoundaryEdge, BoundaryKind};
use crate::fluid::emitter::{EmitterGpu, EmitterUniform, MatterKind};
use crate::fluid::fields::{
    BURN_EXPANSION, FUEL_MAX, FULL_SOLID, SimParamsUniform, SourceUniform, TEMP_MAX,
};
use crate::fluid::solid::{ShapeGpu, SolidUniform};
use crate::scales::Scales;

use super::GpuFluid;

impl GpuFluid {
    pub fn write_solid_uniform(
        &mut self,
        queue: &wgpu::Queue,
        tau_land_sec: f32,
        shapes: &[ShapeGpu],
        preview: Option<ShapeGpu>,
    ) {
        let dims = self.buffers.dims;
        let dt = self.step_dt();
        let u =
            SolidUniform::from_shapes(dims.vel_n, dims.tracer_n, dt, tau_land_sec, shapes, preview);
        self.solid_shape_count = u.shape_count;
        if u.shape_count > 0 {
            self.solid_active = true;
        }
        queue.write_buffer(&self.solid_uniform_buf, 0, bytemuck::bytes_of(&u));
        let force_nu = if self.solver_mode == SolverMode::Incompressible {
            self.viscosity.max(0.0)
        } else {
            0.0
        };
        self.forces
            .write_params(queue, dims.vel_n, u.shape_count, dims.dx(), force_nu);
    }

    pub fn write_boundary_uniform(
        &self,
        queue: &wgpu::Queue,
        hover: Option<(BoundaryEdge, u8, u8, BoundaryKind)>,
        selected: Option<usize>,
    ) {
        let u = self.boundary.to_uniform(hover, selected);
        queue.write_buffer(&self.boundary_uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    pub fn write_emitter_uniform(&mut self, queue: &wgpu::Queue, dt: f32, emitters: &[EmitterGpu]) {
        self.write_emitter_uniform_at(queue, dt, 0.0, emitters);
    }

    pub fn write_emitter_uniform_at(
        &mut self,
        queue: &wgpu::Queue,
        dt: f32,
        sim_time: f32,
        emitters: &[EmitterGpu],
    ) {
        let dims = self.buffers.dims;
        let u = EmitterUniform::from_emitters_at(dims.vel_n, dims.tracer_n, dt, sim_time, emitters);
        self.emitter_count = u.count;
        self.emitter_vel = false;
        self.emitter_tracer = false;
        self.emitter_temp = false;
        self.emitter_euler = false;
        for e in emitters.iter().filter(|e| e.is_active()) {
            let jet = e.jet_power() > 1e-4;
            let heat = e.signed_heat().abs() > 1e-4;
            let smoke = e.matter() == MatterKind::Smoke && e.matter_rate() > 1e-4;
            let fuel = e.matter() == MatterKind::Fuel && e.matter_rate() > 1e-4;
            self.emitter_vel |= jet;
            self.emitter_tracer |= smoke;
            self.emitter_temp |= heat || fuel;
            self.emitter_euler |= jet || heat || fuel || e.is_one_shot() || e.is_acoustic();
        }
        queue.write_buffer(&self.emitter_uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    pub fn write_step_uniforms(
        &mut self,
        queue: &wgpu::Queue,
        dt: f32,
        vorticity_eps: f32,
        buoyancy: f32,
        temp_relax: f32,
        mut source: SourceUniform,
    ) {
        let dims = self.buffers.dims;
        let scales = Scales::new(self.domain_m);
        let dt_eff = self.step_dt();
        let dt = if self.solver_mode == SolverMode::Compressible {
            dt_eff
        } else {
            dt
        };
        if self.solver_mode == SolverMode::Compressible {
            source.dt = dt_eff;
        }
        self.source_mode = source.mode;
        let alpha_t = scales.thermal_diff_sim() * dt_eff / (dims.dx() * dims.dx());
        let mut diff_substeps = ((alpha_t / 0.18).ceil() as u32).max(2);
        if diff_substeps % 2 == 1 {
            diff_substeps += 1;
        }
        self.diff_substeps = diff_substeps;

        let params = SimParamsUniform {
            vel_n: dims.vel_n,
            tracer_n: dims.tracer_n,
            dt,
            dx: dims.dx(),
            vorticity_eps,
            buoyancy: scales.ref_accel_to_sim(buoyancy),
            temp_relax,
            temp_max: TEMP_MAX,
            vel_blocks: self.buffers.vel_blocks,
            tracer_blocks: self.buffers.tracer_blocks,
            viscosity: self.viscosity.max(0.0),
            fuel_max: FUEL_MAX,
            burn_expansion: BURN_EXPANSION,
            full_solid: FULL_SOLID,
            probe_uv: self.probe_uv,
            thermal_diff: scales.thermal_diff_sim(),
            fuel_diff: scales.fuel_diff_sim(),
            solver_mode: u32::from(self.solver_mode == SolverMode::Compressible),
            diff_substeps,
        };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.source_buf, 0, bytemuck::bytes_of(&source));
    }
}
