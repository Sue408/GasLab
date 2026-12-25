use crate::config::PressureSolverKind;
use crate::fluid::emitter::EmitterPipelines;
use crate::fluid::fields::FluidBuffers;
use crate::fluid::multigrid::MultigridSolver;
use crate::fluid::pipelines::{
    FluidPipelines, buf_entry, make_bg, make_bgl, make_compute, make_pl, make_wgsl, storage_entry,
    uniform_entry,
};
use crate::fluid::solid::SolidPipelines;
use crate::fluid::thermal::{ThermalClearKind, ThermalPipelines};
use crate::gpu::buffers::create_zeroed_storage_buffer;
use crate::gpu::profiler::StepTsWriter;

const DIFFUSE_PAIRS: u32 = 4;

pub struct IncompressibleStepArgs {
    pub pressure_solver: PressureSolverKind,
    pub rbgs_iters: u32,
    pub vorticity_eps: f32,
    pub buoyancy: f32,
    pub viscosity: f32,
    pub has_source: bool,
    pub has_emitters: bool,
    pub has_solids: bool,
    pub source_mode: u32,
    pub emitter_vel: bool,
    pub emitter_tracer: bool,
    pub emitter_temp: bool,
    pub diff_substeps: u32,
    pub tracer_f16: bool,
}

/// Complete incompressible MAC-grid solver (2nd-order symmetric MacCormack velocity advection,
/// implicit symmetric viscous diffusion, Boussinesq/ideal-gas buoyancy, vorticity confinement,
/// symmetric Multigrid/RBGS projection, Low-Mach fuel combustion).
pub struct IncompressibleSolver {
    multigrid: MultigridSolver,
    thermal: ThermalPipelines,
    diffuse_u: wgpu::ComputePipeline,
    diffuse_v: wgpu::ComputePipeline,
    diffuse_bgs: [wgpu::BindGroup; 2],
    u_rhs: wgpu::Buffer,
    v_rhs: wgpu::Buffer,
    rbgs_flip: bool,
}

impl IncompressibleSolver {
    pub fn new(
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        params_buf: &wgpu::Buffer,
        bc_buf: &wgpu::Buffer,
    ) -> Self {
        let f32_bytes = std::mem::size_of::<f32>() as u64;
        let u_rhs = create_zeroed_storage_buffer(
            device,
            "diffuse-u-rhs",
            buffers.dims.u_faces() as u64 * f32_bytes,
            wgpu::BufferUsages::COPY_DST,
        );
        let v_rhs = create_zeroed_storage_buffer(
            device,
            "diffuse-v-rhs",
            buffers.dims.v_faces() as u64 * f32_bytes,
            wgpu::BufferUsages::COPY_DST,
        );

        let diff_mod = make_wgsl(
            device,
            "diffuse-vel-shader",
            include_str!("shaders/diffuse_vel.wgsl"),
        );
        let diff_bgl = make_bgl(
            device,
            "diffuse-vel-bgl",
            &[
                uniform_entry(0),
                uniform_entry(1),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, false),
            ],
        );
        let diff_pl = make_pl(device, "diffuse-vel-pl", &[Some(&diff_bgl)]);
        let diffuse_u = make_compute(device, "diffuse-u", &diff_pl, &diff_mod, "diffuse_u");
        let diffuse_v = make_compute(device, "diffuse-v", &diff_pl, &diff_mod, "diffuse_v");

        let u_pair = [&buffers.u.a, &buffers.u.b];
        let v_pair = [&buffers.v.a, &buffers.v.b];
        let diffuse_bgs = std::array::from_fn(|vs| {
            let dst = 1 - vs;
            make_bg(
                device,
                "diffuse-vel-bg",
                &diff_bgl,
                &[
                    buf_entry(0, params_buf),
                    buf_entry(1, bc_buf),
                    buf_entry(2, u_pair[vs]),
                    buf_entry(3, &u_rhs),
                    buf_entry(4, u_pair[dst]),
                    buf_entry(5, v_pair[vs]),
                    buf_entry(6, &v_rhs),
                    buf_entry(7, v_pair[dst]),
                ],
            )
        });

        Self {
            multigrid: MultigridSolver::new(device, buffers, params_buf, bc_buf),
            thermal: ThermalPipelines::new(device, buffers, params_buf, bc_buf),
            diffuse_u,
            diffuse_v,
            diffuse_bgs,
            u_rhs,
            v_rhs,
            rbgs_flip: false,
        }
    }

    pub fn mg_level_count(&self) -> usize {
        self.multigrid.level_count()
    }

    /// Runs the implicit viscous diffusion solve on the current velocity buffers.
    pub(super) fn encode_viscous_diffusion(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &FluidBuffers,
    ) {
        let dims = buffers.dims;
        let wg_vel = dims.vel_n.div_ceil(16);
        let wg_vel_faces = (dims.vel_n + 1).div_ceil(16);
        let f32_bytes = std::mem::size_of::<f32>() as u64;
        encoder.copy_buffer_to_buffer(
            buffers.u.read(),
            0,
            &self.u_rhs,
            0,
            dims.u_faces() as u64 * f32_bytes,
        );
        encoder.copy_buffer_to_buffer(
            buffers.v.read(),
            0,
            &self.v_rhs,
            0,
            dims.v_faces() as u64 * f32_bytes,
        );
        let vs0 = usize::from(buffers.u.is_swapped());
        let vs1 = 1 - vs0;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("diffuse-vel-pass"),
            timestamp_writes: None,
        });
        // Even number of ping-pong sweeps preserves buffer swap parity and exact symmetry.
        for _ in 0..DIFFUSE_PAIRS {
            pass.set_bind_group(0, &self.diffuse_bgs[vs0], &[]);
            pass.set_pipeline(&self.diffuse_u);
            pass.dispatch_workgroups(wg_vel_faces, wg_vel, 1);
            pass.set_pipeline(&self.diffuse_v);
            pass.dispatch_workgroups(wg_vel, wg_vel_faces, 1);

            pass.set_bind_group(0, &self.diffuse_bgs[vs1], &[]);
            pass.set_pipeline(&self.diffuse_u);
            pass.dispatch_workgroups(wg_vel_faces, wg_vel, 1);
            pass.set_pipeline(&self.diffuse_v);
            pass.dispatch_workgroups(wg_vel, wg_vel_faces, 1);
        }
        drop(pass);
    }

    pub fn mg_vcycles(&self) -> u32 {
        self.multigrid.vcycles
    }

    pub fn set_mg_vcycles(&mut self, cycles: u32) {
        self.multigrid.vcycles = cycles;
    }

    pub fn clear_channel(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        vel_n: u32,
        vel_swap_idx: usize,
        kind: ThermalClearKind,
    ) {
        self.thermal
            .encode_clear_channel(encoder, vel_n, vel_swap_idx, kind);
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
                let sm = args.source_mode;
                let vel = matches!(sm, 1 | 3 | 6 | 7);
                let tracer = matches!(sm, 1 | 2);
                let temp = matches!(sm, 4 | 5 | 7 | 8);
                if args.tracer_f16 {
                    let src = pipelines
                        .sources_f16
                        .as_ref()
                        .expect("f16 source pipelines");
                    if vel || tracer || temp {
                        pass.set_bind_group(0, &src.bgs[vs][ts_idx], &[]);
                    }
                    if vel {
                        pass.set_pipeline(&src.apply_vel_sources);
                        pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
                    }
                    if tracer {
                        pass.set_pipeline(&src.apply_tracer_sources);
                        pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                    }
                    if temp {
                        pass.set_pipeline(&src.apply_temp_sources);
                        pass.dispatch_workgroups(wg_vel, wg_vel, 1);
                    }
                } else {
                    if vel || tracer || temp {
                        pass.set_bind_group(0, &pipelines.sources_bgs[vs][ts_idx], &[]);
                    }
                    if vel {
                        pass.set_pipeline(&pipelines.apply_vel_sources);
                        pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
                    }
                    if tracer {
                        pass.set_pipeline(&pipelines.apply_tracer_sources);
                        pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                    }
                    if temp {
                        pass.set_pipeline(&pipelines.apply_temp_sources);
                        pass.dispatch_workgroups(wg_vel, wg_vel, 1);
                    }
                }
            }
            if args.has_emitters {
                if args.tracer_f16 {
                    let em = emitters.f16.as_ref().expect("f16 emitter pipelines");
                    pass.set_bind_group(0, &em.bgs[vs][ts_idx], &[]);
                    if args.emitter_vel {
                        pass.set_pipeline(&em.apply_vel);
                        pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
                    }
                    if args.emitter_tracer {
                        pass.set_pipeline(&em.apply_tracer);
                        pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                    }
                    if args.emitter_temp {
                        pass.set_pipeline(&em.apply_temp);
                        pass.dispatch_workgroups(wg_vel, wg_vel, 1);
                    }
                } else {
                    pass.set_bind_group(0, &emitters.bgs[vs][ts_idx], &[]);
                    if args.emitter_vel {
                        pass.set_pipeline(&emitters.apply_vel);
                        pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
                    }
                    if args.emitter_tracer {
                        pass.set_pipeline(&emitters.apply_tracer);
                        pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                    }
                    if args.emitter_temp {
                        pass.set_pipeline(&emitters.apply_temp);
                        pass.dispatch_workgroups(wg_vel, wg_vel, 1);
                    }
                }
            }
        }

        // 2. MAC velocity 2nd-order symmetric MacCormack self-advection -> swap u, v
        {
            let vs = usize::from(buffers.u.is_swapped());
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("advect-vel-pass"),
                timestamp_writes: ts_w(2),
            });
            pass.set_bind_group(0, &pipelines.advect_vel_bgs[vs], &[]);
            pass.set_pipeline(&pipelines.advect_u_forward);
            pass.dispatch_workgroups(wg_vel_faces, wg_vel, 1);
            pass.set_pipeline(&pipelines.advect_v_forward);
            pass.dispatch_workgroups(wg_vel, wg_vel_faces, 1);
            pass.set_bind_group(0, &pipelines.advect_vel_bwd_bgs[vs], &[]);
            pass.set_pipeline(&pipelines.advect_u_backward);
            pass.dispatch_workgroups(wg_vel_faces, wg_vel, 1);
            pass.set_pipeline(&pipelines.advect_v_backward);
            pass.dispatch_workgroups(wg_vel, wg_vel_faces, 1);
            pass.set_bind_group(0, &pipelines.advect_vel_bgs[vs], &[]);
            pass.set_pipeline(&pipelines.advect_u_combine);
            pass.dispatch_workgroups(wg_vel_faces, wg_vel, 1);
            pass.set_pipeline(&pipelines.advect_v_combine);
            pass.dispatch_workgroups(wg_vel, wg_vel_faces, 1);
        }
        buffers.u.swap();
        buffers.v.swap();

        // 2b. Optional symmetric implicit viscous diffusion: (I - nu*dt*lap) u^{n+1} = u*
        if args.viscosity > 1e-7 {
            self.encode_viscous_diffusion(encoder, buffers);
        }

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
        if args.has_solids {
            let vs = usize::from(buffers.u.is_swapped());
            let ts_idx = usize::from(buffers.tracer.is_swapped());
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("solid-drag-pass"),
                timestamp_writes: ts_w(4),
            });
            if args.tracer_f16 {
                let f16 = solid.f16.as_ref().expect("f16 solid pipelines");
                pass.set_bind_group(0, &f16.bgs[vs][ts_idx], &[]);
                pass.set_pipeline(&f16.apply_drag);
            } else {
                pass.set_bind_group(0, &solid.bgs[vs][ts_idx], &[]);
                pass.set_pipeline(&solid.apply_drag);
            }
            pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
        } else if let Some(ts) = ts {
            let _pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("skipped-pass"),
                timestamp_writes: Some(ts.compute_writes(4)),
            });
        }

        // 4-6. Optional vorticity confinement + boundaries + projection + post-projection vorticity
        self.encode_projection(
            encoder,
            buffers,
            pipelines,
            args.pressure_solver,
            args.rbgs_iters,
            args.vorticity_eps,
            ts,
        );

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

            // Diffusion acts on the corrected advected field; pairs ping-pong temp_out <-> temp_hat.
            pass.set_pipeline(&self.thermal.temp_diffuse);
            let pairs = args.diff_substeps.max(2) / 2;
            for _ in 0..pairs {
                pass.set_bind_group(0, &self.thermal.diff_bgs[vs][0], &[]);
                pass.dispatch_workgroups(wg_vel, wg_vel, 1);
                pass.set_bind_group(0, &self.thermal.diff_bgs[vs][1], &[]);
                pass.dispatch_workgroups(wg_vel, wg_vel, 1);
            }
        }
        buffers.temperature.swap();
    }

    pub fn encode_projection_only(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &FluidBuffers,
        pipelines: &FluidPipelines,
        pressure_solver: PressureSolverKind,
        rbgs_iters: u32,
    ) {
        self.encode_projection(
            encoder,
            buffers,
            pipelines,
            pressure_solver,
            rbgs_iters,
            0.0,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_projection(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &FluidBuffers,
        pipelines: &FluidPipelines,
        pressure_solver: PressureSolverKind,
        rbgs_iters: u32,
        vorticity_eps: f32,
        ts: Option<StepTsWriter<'_>>,
    ) {
        let dims = buffers.dims;
        let wg_vel = dims.vel_n.div_ceil(16);
        let wg_vel_faces = (dims.vel_n + 1).div_ceil(16);
        let ts_w = |slot: u32| ts.map(|t| t.compute_writes(slot));

        // Boundaries + divergence (and optional vorticity confinement force).
        {
            let vs = usize::from(buffers.u.is_swapped());
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pre-project-pass"),
                timestamp_writes: ts_w(5),
            });
            pass.set_bind_group(0, &pipelines.project_bgs[vs], &[]);
            if vorticity_eps > 0.0 {
                pass.set_pipeline(&pipelines.compute_vorticity);
                pass.dispatch_workgroups(wg_vel, wg_vel, 1);
                pass.set_pipeline(&pipelines.apply_vorticity_u);
                pass.dispatch_workgroups(wg_vel_faces, wg_vel, 1);
                pass.set_pipeline(&pipelines.apply_vorticity_v);
                pass.dispatch_workgroups(wg_vel, wg_vel_faces, 1);
            }
            pass.set_pipeline(&pipelines.enforce_boundaries);
            pass.dispatch_workgroups(wg_vel_faces, wg_vel_faces, 1);
            pass.set_pipeline(&pipelines.compute_divergence);
            pass.dispatch_workgroups(wg_vel, wg_vel, 1);
        }

        // Pressure solve (symmetric Multigrid V-cycles or alternating Red-Black SOR).
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pressure-solve-pass"),
                timestamp_writes: ts_w(6),
            });
            match pressure_solver {
                PressureSolverKind::Multigrid => self.multigrid.encode_solve(&mut pass),
                PressureSolverKind::Rbgs => {
                    let (p0, p1) = if self.rbgs_flip {
                        (&pipelines.rbgs_black, &pipelines.rbgs_red)
                    } else {
                        (&pipelines.rbgs_red, &pipelines.rbgs_black)
                    };
                    self.rbgs_flip = !self.rbgs_flip;
                    pass.set_bind_group(0, &pipelines.rbgs_bg, &[]);
                    for _ in 0..rbgs_iters {
                        pass.set_pipeline(p0);
                        pass.dispatch_workgroups(wg_vel, wg_vel, 1);
                        pass.set_pipeline(p1);
                        pass.dispatch_workgroups(wg_vel, wg_vel, 1);
                    }
                }
            }
        }

        // Subtract pressure gradient + post-projection vorticity.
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
