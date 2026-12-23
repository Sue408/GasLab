pub mod boundary;
mod diagnostics;
pub mod emitter;
pub mod fields;
pub mod multigrid;
mod pipelines;
pub mod solid;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_bc;
#[cfg(test)]
mod tests_emitter;
#[cfg(test)]
mod tests_extra;
#[cfg(test)]
mod tests_mg;
#[cfg(test)]
mod tests_solid;
mod thermal;

use crate::config::PressureSolverKind;
use crate::gpu::profiler::StepTsWriter;
use boundary::{BoundaryConfig, BoundaryEdge, BoundaryKind, BoundaryUniform};
use diagnostics::{DiagnosticsPipelines, StatsReadback};
use emitter::{EmitterGpu, EmitterPipelines, EmitterUniform};
use fields::{FluidBuffers, GridDims, SimParamsUniform, SimStats, SourceUniform, TEMP_MAX};
use multigrid::MultigridSolver;
use pipelines::FluidPipelines;
use solid::{ShapeGpu, SolidPipelines, SolidUniform};
use thermal::ThermalPipelines;

pub const DEFAULT_RBGS_ITERS: u32 = 64;

pub struct GpuFluid {
    pub buffers: FluidBuffers,
    pipelines: FluidPipelines,
    multigrid: MultigridSolver,
    diagnostics: DiagnosticsPipelines,
    thermal: ThermalPipelines,
    solid: SolidPipelines,
    emitters: EmitterPipelines,
    params_buf: wgpu::Buffer,
    source_buf: wgpu::Buffer,
    pub solid_uniform_buf: wgpu::Buffer,
    pub boundary_uniform_buf: wgpu::Buffer,
    emitter_uniform_buf: wgpu::Buffer,
    emitter_count: u32,
    readback: StatsReadback,
    pub pressure_solver: PressureSolverKind,
    pub rbgs_iters: u32,
    rbgs_flip: bool,
    pub boundary: BoundaryConfig,
}

fn make_uniform_buf<T>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: std::mem::size_of::<T>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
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
        let multigrid = MultigridSolver::new(device, &buffers, &params_buf, &boundary_uniform_buf);
        let diagnostics = DiagnosticsPipelines::new(device, &buffers, &params_buf);
        let thermal = ThermalPipelines::new(device, &buffers, &params_buf, &boundary_uniform_buf);
        let solid = SolidPipelines::new(device, &buffers, &solid_uniform_buf);
        let emitters = EmitterPipelines::new(device, &buffers, &emitter_uniform_buf);

        Self {
            buffers,
            pipelines,
            multigrid,
            diagnostics,
            thermal,
            solid,
            emitters,
            params_buf,
            source_buf,
            solid_uniform_buf,
            boundary_uniform_buf,
            emitter_uniform_buf,
            emitter_count: 0,
            readback,
            pressure_solver: PressureSolverKind::Multigrid,
            rbgs_iters: DEFAULT_RBGS_ITERS,
            rbgs_flip: false,
            boundary: BoundaryConfig::closed(),
        }
    }

    pub fn mg_level_count(&self) -> usize {
        self.multigrid.level_count()
    }

    pub fn mg_vcycles(&self) -> u32 {
        self.multigrid.vcycles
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
        let (n, vs) = (self.buffers.dims.vel_n, self.vel_swap_index());
        self.thermal.encode_clear_channel(encoder, n, vs, true);
    }

    pub fn clear_flow(&self, encoder: &mut wgpu::CommandEncoder) {
        self.buffers.clear_flow(encoder);
    }

    pub fn clear_temperature(&self, encoder: &mut wgpu::CommandEncoder) {
        let (n, vs) = (self.buffers.dims.vel_n, self.vel_swap_index());
        self.thermal.encode_clear_channel(encoder, n, vs, false);
    }

    pub fn clear_solids(&self, encoder: &mut wgpu::CommandEncoder) {
        self.buffers.clear_solids(encoder);
    }

    pub fn reset(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.buffers.clear_all(encoder);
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
        source: SourceUniform,
    ) {
        let dims = self.buffers.dims;
        let params = SimParamsUniform {
            vel_n: dims.vel_n,
            tracer_n: dims.tracer_n,
            dt,
            dx: dims.dx(),
            vorticity_eps,
            buoyancy,
            temp_relax,
            temp_max: TEMP_MAX,
            vel_blocks: self.buffers.vel_blocks,
            tracer_blocks: self.buffers.tracer_blocks,
            _pad0: 0,
            _pad1: 0,
        };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.source_buf, 0, bytemuck::bytes_of(&source));
        self.write_boundary_uniform(queue, None, None);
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
        let wg_vel_faces = (dims.vel_n + 1).div_ceil(16);
        let wg_tracer = dims.tracer_n.div_ceil(16);
        let ts_w = |slot: u32| ts.map(|t| t.compute_writes(slot));

        // 0. Soft solid fraction linear progression toward shape target SDF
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

        // 1. Sources + persistent emitters (in-place on current read buffers)
        let has_emitters = self.emitter_count > 0;
        if has_source || has_emitters {
            let vs = self.vel_swap_index();
            let ts_idx = self.tracer_swap_index();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sources-pass"),
                timestamp_writes: ts_w(1),
            });
            if has_source {
                pass.set_bind_group(0, &self.pipelines.sources_bgs[vs][ts_idx], &[]);
                pass.set_pipeline(&self.pipelines.apply_vel_sources);
                pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
                pass.set_pipeline(&self.pipelines.apply_tracer_sources);
                pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                pass.set_pipeline(&self.pipelines.apply_temp_sources);
                pass.dispatch_workgroups(wg_vel, wg_vel, 1);
            }
            if has_emitters {
                pass.set_bind_group(0, &self.emitters.bgs[vs][ts_idx], &[]);
                pass.set_pipeline(&self.emitters.apply_vel);
                pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
                pass.set_pipeline(&self.emitters.apply_tracer);
                pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                pass.set_pipeline(&self.emitters.apply_temp);
                pass.dispatch_workgroups(wg_vel, wg_vel, 1);
            }
        }

        // 2. MAC velocity semi-Lagrangian RK2 self-advection -> swap u, v
        {
            let vs = self.vel_swap_index();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("advect-vel-pass"),
                timestamp_writes: ts_w(2),
            });
            pass.set_bind_group(0, &self.pipelines.advect_vel_bgs[vs], &[]);
            pass.set_pipeline(&self.pipelines.advect_u);
            pass.dispatch_workgroups(wg_vel_faces, wg_vel, 1);
            pass.set_pipeline(&self.pipelines.advect_v);
            pass.dispatch_workgroups(wg_vel, wg_vel_faces, 1);
        }
        self.buffers.u.swap();
        self.buffers.v.swap();

        // 3. Boussinesq buoyancy + implicit soft-solid drag on advected velocity
        if buoyancy > 0.0 {
            let vs = self.vel_swap_index();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("buoyancy-pass"),
                timestamp_writes: ts_w(3),
            });
            pass.set_bind_group(0, &self.thermal.bgs[vs], &[]);
            pass.set_pipeline(&self.thermal.apply_buoyancy);
            pass.dispatch_workgroups(wg_vel, wg_vel_faces, 1);
        }
        {
            let vs = self.vel_swap_index();
            let ts_idx = self.tracer_swap_index();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("solid-drag-pass"),
                timestamp_writes: ts_w(4),
            });
            pass.set_bind_group(0, &self.solid.bgs[vs][ts_idx], &[]);
            pass.set_pipeline(&self.solid.apply_drag);
            pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
        }

        // 4. Optional vorticity confinement force + boundaries + divergence
        {
            let vs = self.vel_swap_index();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pre-project-pass"),
                timestamp_writes: ts_w(5),
            });
            pass.set_bind_group(0, &self.pipelines.project_bgs[vs], &[]);
            if vorticity_eps > 0.0 {
                pass.set_pipeline(&self.pipelines.compute_vorticity);
                pass.dispatch_workgroups(wg_vel, wg_vel, 1);
                pass.set_pipeline(&self.pipelines.apply_vorticity_faces);
                pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
            }
            pass.set_pipeline(&self.pipelines.enforce_boundaries);
            pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
            pass.set_pipeline(&self.pipelines.compute_divergence);
            pass.dispatch_workgroups(wg_vel, wg_vel, 1);
        }

        // 5. Pressure solve (Multigrid V-cycles or Red-Black SOR, warm-started)
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pressure-solve-pass"),
                timestamp_writes: ts_w(6),
            });
            match self.pressure_solver {
                PressureSolverKind::Multigrid => {
                    self.multigrid.encode_solve(&mut pass);
                }
                PressureSolverKind::Rbgs => {
                    let (p0, p1) = if self.rbgs_flip {
                        (&self.pipelines.rbgs_black, &self.pipelines.rbgs_red)
                    } else {
                        (&self.pipelines.rbgs_red, &self.pipelines.rbgs_black)
                    };
                    self.rbgs_flip = !self.rbgs_flip;
                    pass.set_bind_group(0, &self.pipelines.rbgs_bg, &[]);
                    for _ in 0..self.rbgs_iters {
                        pass.set_pipeline(p0);
                        pass.dispatch_workgroups(wg_vel, wg_vel, 1);
                        pass.set_pipeline(p1);
                        pass.dispatch_workgroups(wg_vel, wg_vel, 1);
                    }
                }
            }
        }

        // 6. Subtract pressure gradient + post-projection vorticity
        {
            let vs = self.vel_swap_index();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("post-project-pass"),
                timestamp_writes: ts_w(7),
            });
            pass.set_bind_group(0, &self.pipelines.project_bgs[vs], &[]);
            pass.set_pipeline(&self.pipelines.subtract_gradient);
            pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
            pass.set_pipeline(&self.pipelines.compute_vorticity);
            pass.dispatch_workgroups(wg_vel, wg_vel, 1);
        }

        // 7. Temperature MacCormack advection + environmental relaxation -> swap temperature
        {
            let vs = self.vel_swap_index();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("advect-temp-pass"),
                timestamp_writes: ts_w(8),
            });
            pass.set_bind_group(0, &self.thermal.bgs[vs], &[]);
            pass.set_pipeline(&self.thermal.temp_forward);
            pass.dispatch_workgroups(wg_vel, wg_vel, 1);
            pass.set_pipeline(&self.thermal.temp_backward);
            pass.dispatch_workgroups(wg_vel, wg_vel, 1);
            pass.set_pipeline(&self.thermal.temp_combine);
            pass.dispatch_workgroups(wg_vel, wg_vel, 1);
        }
        self.buffers.temperature.swap();

        // 8. Tracer MacCormack / BFECC advection -> swap tracer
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

        // 9. Clean residual fields inside full solids (s >= 0.98)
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

        // 10. GPU parallel reduction -> SimStats + subtract mean pressure
        self.encode_reduce_with_ts(encoder, ts_w(11));
        {
            let vs = self.vel_swap_index();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subtract-mean-p-pass"),
                timestamp_writes: ts_w(12),
            });
            pass.set_bind_group(0, &self.pipelines.project_bgs[vs], &[]);
            pass.set_pipeline(&self.pipelines.subtract_mean_p);
            pass.dispatch_workgroups(wg_vel, wg_vel, 1);
        }

        debug_assert_eq!(
            self.buffers.u.is_swapped(),
            self.buffers.temperature.is_swapped()
        );
    }

    pub fn encode_reduce(&self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_reduce_with_ts(encoder, None);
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
