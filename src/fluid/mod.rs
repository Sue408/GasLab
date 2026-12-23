pub mod boundary;
mod compressible;
mod diagnostics;
pub mod emitter;
pub mod fields;
mod incompressible;
pub mod multigrid;
mod pipelines;
pub mod solid;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_bc;
#[cfg(test)]
mod tests_compressible;
#[cfg(test)]
mod tests_emitter;
#[cfg(test)]
mod tests_extra;
#[cfg(test)]
mod tests_m1;
#[cfg(test)]
mod tests_mg;
#[cfg(test)]
mod tests_solid;
#[cfg(test)]
mod tests_u4;
mod thermal;

use crate::config::{FIXED_DT, PressureSolverKind, SolverMode};
use crate::gpu::profiler::StepTsWriter;
use crate::scales::Scales;
use boundary::{BoundaryConfig, BoundaryEdge, BoundaryKind, BoundaryUniform};
use compressible::CompressibleSolver;
use diagnostics::{DiagnosticsPipelines, StatsReadback};
use emitter::{EmitterGpu, EmitterPipelines, EmitterUniform};
use fields::{
    BURN_EXPANSION, FUEL_MAX, FULL_SOLID, FluidBuffers, GridDims, SimParamsUniform, SimStats,
    SourceUniform, TEMP_MAX,
};
use incompressible::{IncompressibleSolver, IncompressibleStepArgs};
use pipelines::FluidPipelines;
use solid::{ShapeGpu, SolidPipelines, SolidUniform};

pub const DEFAULT_RBGS_ITERS: u32 = 64;

/// Shared fluid simulation host owning domain buffers, uniforms, common passes (solids,
/// OKLab tracer advection, stats reduction), and delegating fluid dynamics to the active solver.
pub struct GpuFluid {
    pub buffers: FluidBuffers,
    pipelines: FluidPipelines,
    incompressible: IncompressibleSolver,
    compressible: CompressibleSolver,
    diagnostics: DiagnosticsPipelines,
    solid: SolidPipelines,
    emitters: EmitterPipelines,
    params_buf: wgpu::Buffer,
    source_buf: wgpu::Buffer,
    pub solid_uniform_buf: wgpu::Buffer,
    pub boundary_uniform_buf: wgpu::Buffer,
    emitter_uniform_buf: wgpu::Buffer,
    emitter_count: u32,
    readback: StatsReadback,
    pub solver_mode: SolverMode,
    pub pressure_solver: PressureSolverKind,
    pub rbgs_iters: u32,
    pub viscosity: f32,
    pub probe_uv: [f32; 2],
    pub boundary: BoundaryConfig,
    pub domain_m: f32,
    pub diff_substeps: u32,
}

fn make_uniform_buf<T>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: std::mem::size_of::<T>() as u64,
        usage: wgpu::BufferUsages::UNIFORM
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

impl GpuFluid {
    pub fn new(device: &wgpu::Device, dims: GridDims) -> Self {
        let buffers = FluidBuffers::new(device, dims);
        let params_buf = make_uniform_buf::<SimParamsUniform>(device, "sim-params-uniform");
        let source_buf = make_uniform_buf::<SourceUniform>(device, "source-uniform");
        let solid_uniform_buf = make_uniform_buf::<SolidUniform>(device, "solid-uniform");
        let boundary_uniform_buf = make_uniform_buf::<BoundaryUniform>(device, "boundary-uniform");
        let emitter_uniform_buf = make_uniform_buf::<EmitterUniform>(device, "emitter-uniform");
        let readback = StatsReadback::new(device);

        let pipelines = FluidPipelines::new(
            device,
            &buffers,
            &params_buf,
            &source_buf,
            &boundary_uniform_buf,
        );
        let incompressible =
            IncompressibleSolver::new(device, &buffers, &params_buf, &boundary_uniform_buf);
        let compressible = CompressibleSolver::new(
            device,
            &buffers,
            &source_buf,
            &solid_uniform_buf,
            &boundary_uniform_buf,
            &emitter_uniform_buf,
        );
        let diagnostics = DiagnosticsPipelines::new(device, &buffers, &params_buf);
        let solid = SolidPipelines::new(device, &buffers, &solid_uniform_buf);
        let emitters = EmitterPipelines::new(device, &buffers, &params_buf, &emitter_uniform_buf);

        Self {
            buffers,
            pipelines,
            incompressible,
            compressible,
            diagnostics,
            solid,
            emitters,
            params_buf,
            source_buf,
            solid_uniform_buf,
            boundary_uniform_buf,
            emitter_uniform_buf,
            emitter_count: 0,
            readback,
            solver_mode: SolverMode::Incompressible,
            pressure_solver: PressureSolverKind::Multigrid,
            rbgs_iters: DEFAULT_RBGS_ITERS,
            viscosity: 0.0,
            probe_uv: [-1.0, -1.0],
            boundary: BoundaryConfig::closed(),
            domain_m: 1.0,
            diff_substeps: 2,
        }
    }

    /// Time advanced by one outer encode_step (physical seconds for Low-Mach, acoustic time for Supersonic).
    pub fn step_dt(&self) -> f32 {
        match self.solver_mode {
            SolverMode::Incompressible => FIXED_DT,
            SolverMode::Compressible => self.compressible.outer_dt(),
        }
    }

    pub fn mg_level_count(&self) -> usize {
        self.incompressible.mg_level_count()
    }

    pub fn mg_vcycles(&self) -> u32 {
        self.incompressible.mg_vcycles()
    }

    pub fn set_mg_vcycles(&mut self, cycles: u32) {
        self.incompressible.set_mg_vcycles(cycles);
    }

    pub fn compressible_conserved(&self) -> Option<&wgpu::Buffer> {
        (self.solver_mode == SolverMode::Compressible).then(|| self.compressible.conserved.read())
    }

    pub fn compressible_schedule(&self) -> Option<(u32, f32)> {
        (self.solver_mode == SolverMode::Compressible).then(|| self.compressible.schedule())
    }

    pub fn dims(&self) -> GridDims {
        self.buffers.dims
    }

    pub fn vel_swap_index(&self) -> usize {
        usize::from(self.buffers.u.is_swapped())
    }

    pub fn tracer_swap_index(&self) -> usize {
        usize::from(self.buffers.tracer.is_swapped())
    }

    pub fn cached_stats(&self) -> SimStats {
        self.readback.cached
    }

    pub fn clear_tracer(&self, encoder: &mut wgpu::CommandEncoder) {
        self.buffers.clear_tracer(encoder);
        if self.solver_mode == SolverMode::Incompressible {
            self.incompressible.clear_channel(
                encoder,
                self.buffers.dims.vel_n,
                self.vel_swap_index(),
                true,
            );
        }
    }

    pub fn clear_flow(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.buffers.clear_flow(encoder);
        self.compressible.encode_reset_ambient(encoder);
    }

    pub fn clear_temperature(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.solver_mode == SolverMode::Incompressible {
            self.incompressible.clear_channel(
                encoder,
                self.buffers.dims.vel_n,
                self.vel_swap_index(),
                false,
            );
        } else {
            self.buffers.clear_flow(encoder);
            self.buffers.clear_temperature(encoder);
            self.compressible.encode_reset_ambient(encoder);
        }
    }

    pub fn clear_solids(&self, encoder: &mut wgpu::CommandEncoder) {
        self.buffers.clear_solids(encoder);
    }

    pub fn reset(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.buffers.clear_all(encoder);
        self.compressible.encode_reset_ambient(encoder);
        self.readback.cached = SimStats::default();
    }

    pub fn write_solid_uniform(
        &self,
        queue: &wgpu::Queue,
        dt: f32,
        tau_land_sec: f32,
        shapes: &[ShapeGpu],
        preview: Option<ShapeGpu>,
    ) {
        let dims = self.buffers.dims;
        let u =
            SolidUniform::from_shapes(dims.vel_n, dims.tracer_n, dt, tau_land_sec, shapes, preview);
        queue.write_buffer(&self.solid_uniform_buf, 0, bytemuck::bytes_of(&u));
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
        let dims = self.buffers.dims;
        let u = EmitterUniform::from_emitters(dims.vel_n, dims.tracer_n, dt, emitters);
        self.emitter_count = u.count;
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

    pub fn encode_step(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        vorticity_eps: f32,
        buoyancy: f32,
        has_source: bool,
    ) {
        self.encode_step_profiled(encoder, vorticity_eps, buoyancy, has_source, None);
    }

    pub fn encode_step_profiled(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        vorticity_eps: f32,
        buoyancy: f32,
        has_source: bool,
        ts: Option<StepTsWriter<'_>>,
    ) {
        debug_assert_eq!(
            self.buffers.u.is_swapped(),
            self.buffers.temperature.is_swapped()
        );
        let dims = self.buffers.dims;
        let wg_vel = dims.vel_n.div_ceil(16);
        let wg_tracer = dims.tracer_n.div_ceil(16);
        let ts_w = |slot: u32| ts.map(|t| t.compute_writes(slot));

        // 0. Shared pre-step: soft solid fraction progression toward shape SDFs
        {
            let vs = self.vel_swap_index();
            let ts_idx = self.tracer_swap_index();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("advance-solid-pass"),
                timestamp_writes: ts_w(0),
            });
            pass.set_bind_group(0, &self.solid.bgs[vs][ts_idx], &[]);
            pass.set_pipeline(&self.solid.advance_solid);
            pass.dispatch_workgroups(wg_vel, wg_vel, 1);
        }

        // 1. Solver-specific dynamics step (swaps u/v/temperature as needed)
        match self.solver_mode {
            SolverMode::Incompressible => {
                self.incompressible.encode_flow_step(
                    encoder,
                    &mut self.buffers,
                    &self.pipelines,
                    &self.solid,
                    &self.emitters,
                    IncompressibleStepArgs {
                        pressure_solver: self.pressure_solver,
                        rbgs_iters: self.rbgs_iters,
                        vorticity_eps,
                        buoyancy,
                        viscosity: self.viscosity.max(0.0),
                        has_source,
                        has_emitters: self.emitter_count > 0,
                        diff_substeps: self.diff_substeps,
                    },
                    ts,
                );
            }
            SolverMode::Compressible => {
                self.compressible.encode_flow_step(
                    encoder,
                    &self.buffers,
                    &self.pipelines,
                    &self.emitters,
                    has_source,
                    self.emitter_count > 0,
                    ts,
                );
            }
        }

        // 2. Shared post-step: 1024^2 OKLab tracer advection -> swap tracer
        {
            let vs = self.vel_swap_index();
            let ts_idx = self.tracer_swap_index();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dye-bfecc-pass"),
                timestamp_writes: ts_w(9),
            });
            pass.set_bind_group(0, &self.pipelines.dye_bgs[vs][ts_idx], &[]);
            pass.set_pipeline(&self.pipelines.dye_forward);
            pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
            pass.set_pipeline(&self.pipelines.dye_backward);
            pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
            pass.set_pipeline(&self.pipelines.dye_combine);
            pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
        }
        self.buffers.tracer.swap();

        // 3. Shared post-step: clean residual fields inside full solids (s >= 0.98)
        {
            let vs = self.vel_swap_index();
            let ts_idx = self.tracer_swap_index();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cleanup-solid-pass"),
                timestamp_writes: ts_w(10),
            });
            pass.set_bind_group(0, &self.solid.bgs[vs][ts_idx], &[]);
            pass.set_pipeline(&self.solid.cleanup_vel_fields);
            pass.dispatch_workgroups(wg_vel, wg_vel, 1);
            pass.set_pipeline(&self.solid.cleanup_tracer);
            pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
        }

        // 4. Shared post-step: GPU parallel reduction -> SimStats (+ incompressible zero-mean p)
        self.encode_reduce_with_ts(encoder, ts_w(11));
        if self.solver_mode == SolverMode::Incompressible {
            self.incompressible
                .encode_subtract_mean_p(encoder, &self.buffers, &self.pipelines, ts);
        }

        debug_assert_eq!(
            self.buffers.u.is_swapped(),
            self.buffers.temperature.is_swapped()
        );
    }

    pub fn encode_reduce(&self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_reduce_with_ts(encoder, None);
    }

    pub fn encode_reduce_profiled(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ts: Option<StepTsWriter<'_>>,
    ) {
        self.encode_reduce_with_ts(encoder, ts.map(|t| t.compute_writes(11)));
    }

    fn encode_reduce_with_ts(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let vs = self.vel_swap_index();
        let ts = self.tracer_swap_index();
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("reduce-stats-pass"),
            timestamp_writes,
        });
        pass.set_pipeline(&self.diagnostics.reduce_vel);
        pass.set_bind_group(0, &self.diagnostics.reduce_vel_bgs[vs], &[]);
        pass.dispatch_workgroups(self.buffers.vel_blocks, 1, 1);

        pass.set_pipeline(&self.diagnostics.reduce_tracer);
        pass.set_bind_group(0, &self.diagnostics.reduce_params_bg, &[]);
        pass.set_bind_group(1, &self.diagnostics.reduce_tracer_bgs[ts], &[]);
        pass.dispatch_workgroups(self.buffers.tracer_blocks, 1, 1);

        pass.set_pipeline(&self.diagnostics.reduce_finalize);
        pass.set_bind_group(0, &self.diagnostics.reduce_params_bg, &[]);
        pass.set_bind_group(2, &self.diagnostics.reduce_finalize_bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    pub fn schedule_stats_copy(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.readback.schedule_copy(encoder, &self.buffers.stats);
    }

    pub fn begin_stats_map(&mut self) {
        self.readback.begin_map();
    }

    pub fn poll_stats(&mut self, device: &wgpu::Device) {
        self.readback.poll(device);
    }
}
