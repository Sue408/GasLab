pub mod boundary;
mod diagnostics;
pub mod fields;
pub mod multigrid;
mod pipelines;
pub mod solid;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_bc;
#[cfg(test)]
mod tests_extra;
#[cfg(test)]
mod tests_mg;
#[cfg(test)]
mod tests_solid;
mod thermal;

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use crate::config::PressureSolverKind;
use crate::gpu::profiler::StepTsWriter;
use boundary::BoundaryConfig;
use diagnostics::DiagnosticsPipelines;
use fields::{FluidBuffers, GridDims, SimParamsUniform, SimStats, SourceUniform, TEMP_MAX};
use multigrid::MultigridSolver;
use pipelines::FluidPipelines;
use solid::{ShapeGpu, SolidPipelines, SolidUniform};
use thermal::ThermalPipelines;

pub const DEFAULT_RBGS_ITERS: u32 = 64;

enum ReadbackState {
    Idle,
    Copied,
    Mapping(Arc<AtomicBool>),
}

pub struct GpuFluid {
    pub buffers: FluidBuffers,
    pipelines: FluidPipelines,
    multigrid: MultigridSolver,
    diagnostics: DiagnosticsPipelines,
    thermal: ThermalPipelines,
    solid: SolidPipelines,
    params_buf: wgpu::Buffer,
    source_buf: wgpu::Buffer,
    pub solid_uniform_buf: wgpu::Buffer,
    stats_staging: wgpu::Buffer,
    readback_state: ReadbackState,
    cached_stats: SimStats,
    pub pressure_solver: PressureSolverKind,
    pub rbgs_iters: u32,
    pub boundary: BoundaryConfig,
}

impl GpuFluid {
    pub fn new(device: &wgpu::Device, dims: GridDims) -> Self {
        let buffers = FluidBuffers::new(device, dims);

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sim-params-uniform"),
            size: std::mem::size_of::<SimParamsUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let source_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("source-uniform"),
            size: std::mem::size_of::<SourceUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let solid_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("solid-uniform"),
            size: std::mem::size_of::<SolidUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stats_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats-staging"),
            size: std::mem::size_of::<SimStats>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let pipelines = FluidPipelines::new(device, &buffers, &params_buf, &source_buf);
        let multigrid = MultigridSolver::new(device, &buffers, &params_buf);
        let diagnostics = DiagnosticsPipelines::new(device, &buffers, &params_buf);
        let thermal = ThermalPipelines::new(device, &buffers, &params_buf);
        let solid = SolidPipelines::new(device, &buffers, &solid_uniform_buf);

        Self {
            buffers,
            pipelines,
            multigrid,
            diagnostics,
            thermal,
            solid,
            params_buf,
            source_buf,
            solid_uniform_buf,
            stats_staging,
            readback_state: ReadbackState::Idle,
            cached_stats: SimStats::default(),
            pressure_solver: PressureSolverKind::Multigrid,
            rbgs_iters: DEFAULT_RBGS_ITERS,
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
        self.cached_stats
    }

    pub fn clear_tracer(&self, encoder: &mut wgpu::CommandEncoder) {
        self.buffers.clear_tracer(encoder);
    }

    pub fn clear_flow(&self, encoder: &mut wgpu::CommandEncoder) {
        self.buffers.clear_flow(encoder);
    }

    pub fn clear_solids(&self, encoder: &mut wgpu::CommandEncoder) {
        self.buffers.clear_solids(encoder);
    }

    pub fn reset(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.buffers.clear_all(encoder);
        self.cached_stats = SimStats::default();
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
        let bc_packed = self.boundary.pack();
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
            bc_packed,
            inflow_speed: self.boundary.inflow_speed,
        };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.source_buf, 0, bytemuck::bytes_of(&source));
        self.multigrid.sync_bc(queue, bc_packed);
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

        // 1. Sources (in-place on current read buffers)
        if has_source {
            let vs = self.vel_swap_index();
            let ts_idx = self.tracer_swap_index();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sources-pass"),
                timestamp_writes: ts_w(1),
            });
            pass.set_bind_group(0, &self.pipelines.sources_bgs[vs][ts_idx], &[]);
            pass.set_pipeline(&self.pipelines.apply_vel_sources);
            pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
            pass.set_pipeline(&self.pipelines.apply_tracer_sources);
            pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
            pass.set_pipeline(&self.pipelines.apply_temp_sources);
            pass.dispatch_workgroups(wg_vel, wg_vel, 1);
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
                    pass.set_bind_group(0, &self.pipelines.rbgs_bg, &[]);
                    for _ in 0..self.rbgs_iters {
                        pass.set_pipeline(&self.pipelines.rbgs_red);
                        pass.dispatch_workgroups(wg_vel, wg_vel, 1);
                        pass.set_pipeline(&self.pipelines.rbgs_black);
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
        if matches!(self.readback_state, ReadbackState::Idle) {
            encoder.copy_buffer_to_buffer(
                &self.buffers.stats,
                0,
                &self.stats_staging,
                0,
                std::mem::size_of::<SimStats>() as u64,
            );
            self.readback_state = ReadbackState::Copied;
        }
    }

    pub fn begin_stats_map(&mut self) {
        if matches!(self.readback_state, ReadbackState::Copied) {
            let ready = Arc::new(AtomicBool::new(false));
            let flag = ready.clone();
            self.stats_staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_ok() {
                        flag.store(true, Ordering::Release);
                    }
                });
            self.readback_state = ReadbackState::Mapping(ready);
        }
    }

    pub fn poll_stats(&mut self, device: &wgpu::Device) {
        let _ = device.poll(wgpu::PollType::Poll);
        let done = match &self.readback_state {
            ReadbackState::Mapping(flag) => flag.load(Ordering::Acquire),
            _ => false,
        };
        if done {
            {
                let view = self
                    .stats_staging
                    .slice(..)
                    .get_mapped_range()
                    .expect("failed to map stats staging range");
                self.cached_stats = *bytemuck::from_bytes::<SimStats>(&view);
            }
            self.stats_staging.unmap();
            self.readback_state = ReadbackState::Idle;
        }
    }
}
