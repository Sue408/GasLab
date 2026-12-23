use crate::config::PressureSolverKind;
use crate::fluid::emitter::EmitterPipelines;
use crate::fluid::fields::FluidBuffers;
use crate::fluid::multigrid::MultigridSolver;
use crate::fluid::pipelines::FluidPipelines;
use crate::fluid::solid::SolidPipelines;
use crate::fluid::thermal::ThermalPipelines;
use crate::gpu::profiler::StepTsWriter;

pub struct IncompressibleStepArgs {
    pub pressure_solver: PressureSolverKind,
    pub rbgs_iters: u32,
    pub vorticity_eps: f32,
    pub buoyancy: f32,
    pub has_source: bool,
    pub has_emitters: bool,
}

/// Complete incompressible MAC-grid solver (RK2 semi-Lagrangian advection, Boussinesq buoyancy,
/// vorticity confinement, symmetric Multigrid/RBGS projection, Low-Mach fuel combustion).
pub struct IncompressibleSolver {
    multigrid: MultigridSolver,
    thermal: ThermalPipelines,
    rbgs_flip: bool,
}

impl IncompressibleSolver {
    pub fn new(
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        params_buf: &wgpu::Buffer,
        bc_buf: &wgpu::Buffer,
    ) -> Self {
        Self {
            multigrid: MultigridSolver::new(device, buffers, params_buf, bc_buf),
            thermal: ThermalPipelines::new(device, buffers, params_buf, bc_buf),
            rbgs_flip: false,
        }
    }

    pub fn mg_level_count(&self) -> usize {
        self.multigrid.level_count()
    }

    pub fn mg_vcycles(&self) -> u32 {
        self.multigrid.vcycles
    }

    pub fn clear_channel(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        vel_n: u32,
        vel_swap_idx: usize,
        clear_fuel: bool,
    ) {
        self.thermal
            .encode_clear_channel(encoder, vel_n, vel_swap_idx, clear_fuel);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_flow_step(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &mut FluidBuffers,
        pipelines: &FluidPipelines,
        solid: &SolidPipelines,
        emitters: &EmitterPipelines,
        args: IncompressibleStepArgs,
        ts: Option<StepTsWriter<'_>>,
    ) {
        let dims = buffers.dims;
        let wg_vel = dims.vel_n.div_ceil(16);
        let wg_vel_faces = (dims.vel_n + 1).div_ceil(16);
        let wg_tracer = dims.tracer_n.div_ceil(16);
        let ts_w = |slot: u32| ts.map(|t| t.compute_writes(slot));

        // 1. Sources + persistent emitters (in-place on current read buffers)
        if args.has_source || args.has_emitters {
            let vs = usize::from(buffers.u.is_swapped());
            let ts_idx = usize::from(buffers.tracer.is_swapped());
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sources-pass"),
                timestamp_writes: ts_w(1),
            });
            if args.has_source {
                pass.set_bind_group(0, &pipelines.sources_bgs[vs][ts_idx], &[]);
                pass.set_pipeline(&pipelines.apply_vel_sources);
                pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
                pass.set_pipeline(&pipelines.apply_tracer_sources);
                pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                pass.set_pipeline(&pipelines.apply_temp_sources);
                pass.dispatch_workgroups(wg_vel, wg_vel, 1);
            }
            if args.has_emitters {
                pass.set_bind_group(0, &emitters.bgs[vs][ts_idx], &[]);
                pass.set_pipeline(&emitters.apply_vel);
                pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
                pass.set_pipeline(&emitters.apply_tracer);
                pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                pass.set_pipeline(&emitters.apply_temp);
                pass.dispatch_workgroups(wg_vel, wg_vel, 1);
            }
        }

        // 2. MAC velocity semi-Lagrangian RK2 self-advection -> swap u, v
        {
            let vs = usize::from(buffers.u.is_swapped());
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("advect-vel-pass"),
                timestamp_writes: ts_w(2),
            });
            pass.set_bind_group(0, &pipelines.advect_vel_bgs[vs], &[]);
            pass.set_pipeline(&pipelines.advect_u);
            pass.dispatch_workgroups(wg_vel_faces, wg_vel, 1);
            pass.set_pipeline(&pipelines.advect_v);
            pass.dispatch_workgroups(wg_vel, wg_vel_faces, 1);
        }
        buffers.u.swap();
        buffers.v.swap();

        // 3. Boussinesq buoyancy + implicit soft-solid drag on advected velocity
        if args.buoyancy > 0.0 {
            let vs = usize::from(buffers.u.is_swapped());
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("buoyancy-pass"),
                timestamp_writes: ts_w(3),
            });
            pass.set_bind_group(0, &self.thermal.bgs[vs], &[]);
            pass.set_pipeline(&self.thermal.apply_buoyancy);
            pass.dispatch_workgroups(wg_vel, wg_vel_faces, 1);
        }
        {
            let vs = usize::from(buffers.u.is_swapped());
            let ts_idx = usize::from(buffers.tracer.is_swapped());
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("solid-drag-pass"),
                timestamp_writes: ts_w(4),
            });
            pass.set_bind_group(0, &solid.bgs[vs][ts_idx], &[]);
            pass.set_pipeline(&solid.apply_drag);
            pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
        }

        // 4. Optional vorticity confinement force + boundaries + divergence
        {
            let vs = usize::from(buffers.u.is_swapped());
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pre-project-pass"),
                timestamp_writes: ts_w(5),
            });
            pass.set_bind_group(0, &pipelines.project_bgs[vs], &[]);
            if args.vorticity_eps > 0.0 {
                pass.set_pipeline(&pipelines.compute_vorticity);
                pass.dispatch_workgroups(wg_vel, wg_vel, 1);
                pass.set_pipeline(&pipelines.apply_vorticity_faces);
                pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
            }
            pass.set_pipeline(&pipelines.enforce_boundaries);
            pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
            pass.set_pipeline(&pipelines.compute_divergence);
            pass.dispatch_workgroups(wg_vel, wg_vel, 1);
        }

        // 5. Pressure solve (symmetric Multigrid V-cycles or alternating Red-Black SOR)
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pressure-solve-pass"),
                timestamp_writes: ts_w(6),
            });
            match args.pressure_solver {
                PressureSolverKind::Multigrid => {
                    self.multigrid.encode_solve(&mut pass);
                }
                PressureSolverKind::Rbgs => {
                    let (p0, p1) = if self.rbgs_flip {
                        (&pipelines.rbgs_black, &pipelines.rbgs_red)
                    } else {
                        (&pipelines.rbgs_red, &pipelines.rbgs_black)
                    };
                    self.rbgs_flip = !self.rbgs_flip;
                    pass.set_bind_group(0, &pipelines.rbgs_bg, &[]);
                    for _ in 0..args.rbgs_iters {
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
            let vs = usize::from(buffers.u.is_swapped());
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("post-project-pass"),
                timestamp_writes: ts_w(7),
            });
            pass.set_bind_group(0, &pipelines.project_bgs[vs], &[]);
            pass.set_pipeline(&pipelines.subtract_gradient);
            pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
            pass.set_pipeline(&pipelines.compute_vorticity);
            pass.dispatch_workgroups(wg_vel, wg_vel, 1);
        }

        // 7. Temperature & fuel MacCormack advection + Low-Mach combustion -> swap temperature
        {
            let vs = usize::from(buffers.u.is_swapped());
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
        buffers.temperature.swap();
    }

    pub fn encode_subtract_mean_p(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &FluidBuffers,
        pipelines: &FluidPipelines,
        ts: Option<StepTsWriter<'_>>,
    ) {
        let wg_vel = buffers.dims.vel_n.div_ceil(16);
        let vs = usize::from(buffers.u.is_swapped());
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("subtract-mean-p-pass"),
            timestamp_writes: ts.map(|t| t.compute_writes(12)),
        });
        pass.set_bind_group(0, &pipelines.project_bgs[vs], &[]);
        pass.set_pipeline(&pipelines.subtract_mean_p);
        pass.dispatch_workgroups(wg_vel, wg_vel, 1);
    }
}
