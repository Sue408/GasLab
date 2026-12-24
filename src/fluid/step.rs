use crate::config::SolverMode;
use crate::fluid::incompressible::IncompressibleStepArgs;
use crate::gpu::profiler::StepTsWriter;

use super::GpuFluid;

fn stamp_skipped_pass(encoder: &mut wgpu::CommandEncoder, ts: Option<StepTsWriter<'_>>, slot: u32) {
    if let Some(ts) = ts {
        let _pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("skipped-pass"),
            timestamp_writes: Some(ts.compute_writes(slot)),
        });
    }
}

impl GpuFluid {
    pub fn encode_step(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        vorticity_eps: f32,
        buoyancy: f32,
        has_source: bool,
    ) {
        self.encode_step_core(encoder, vorticity_eps, buoyancy, has_source, true, None);
    }

    pub fn encode_step_profiled(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        vorticity_eps: f32,
        buoyancy: f32,
        has_source: bool,
        ts: Option<StepTsWriter<'_>>,
    ) {
        self.encode_step_core(encoder, vorticity_eps, buoyancy, has_source, true, ts);
    }

    pub fn encode_step_visual(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        vorticity_eps: f32,
        buoyancy: f32,
        has_source: bool,
        update_tracer: bool,
    ) {
        self.encode_step_core(
            encoder,
            vorticity_eps,
            buoyancy,
            has_source,
            update_tracer,
            None,
        );
    }

    fn encode_step_core(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        vorticity_eps: f32,
        buoyancy: f32,
        has_source: bool,
        update_tracer: bool,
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

        let use_f16 = self.tracer_f16;
        // 0. Shared pre-step: soft solid fraction progression toward shape SDFs
        if self.solid_active {
            let vs = self.vel_swap_index();
            let ts_idx = self.tracer_swap_index();
            let f16 = use_f16.then(|| self.solid.f16.as_ref().expect("f16 solid pipelines"));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("advance-solid-pass"),
                timestamp_writes: ts_w(0),
            });
            if let Some(f16) = f16 {
                pass.set_bind_group(0, &f16.bgs[vs][ts_idx], &[]);
                pass.set_pipeline(&f16.advance_solid);
            } else {
                pass.set_bind_group(0, &self.solid.bgs[vs][ts_idx], &[]);
                pass.set_pipeline(&self.solid.advance_solid);
            }
            pass.dispatch_workgroups(wg_vel, wg_vel, 1);
        } else {
            stamp_skipped_pass(encoder, ts, 0);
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
                        has_emitters: self.emitter_vel || self.emitter_tracer || self.emitter_temp,
                        has_solids: self.solid_active,
                        source_mode: self.source_mode,
                        emitter_vel: self.emitter_vel,
                        emitter_tracer: self.emitter_tracer,
                        emitter_temp: self.emitter_temp,
                        diff_substeps: self.diff_substeps,
                        tracer_f16: use_f16,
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
                    self.source_mode,
                    self.emitter_euler || self.emitter_tracer,
                    self.emitter_euler,
                    self.emitter_tracer,
                    use_f16,
                    ts,
                );
            }
        }

        // 2. Shared post-step: OKLab tracer advection -> swap tracer
        if update_tracer {
            let vs = self.vel_swap_index();
            let ts_idx = self.tracer_swap_index();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dye-bfecc-pass"),
                timestamp_writes: ts_w(9),
            });
            if let Some(f16) =
                use_f16.then(|| self.pipelines.dye_f16.as_ref().expect("f16 dye pipelines"))
            {
                pass.set_bind_group(0, &f16.bgs[vs][ts_idx], &[]);
                if self.tracer_single_pass {
                    pass.set_pipeline(&f16.dye_single);
                    pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                } else {
                    pass.set_pipeline(&f16.dye_forward);
                    pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                    pass.set_pipeline(&f16.dye_backward);
                    pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                    pass.set_pipeline(&f16.dye_combine);
                    pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                }
            } else {
                pass.set_bind_group(0, &self.pipelines.dye_bgs[vs][ts_idx], &[]);
                if self.tracer_single_pass {
                    pass.set_pipeline(&self.pipelines.dye_single);
                    pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                } else {
                    pass.set_pipeline(&self.pipelines.dye_forward);
                    pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                    pass.set_pipeline(&self.pipelines.dye_backward);
                    pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                    pass.set_pipeline(&self.pipelines.dye_combine);
                    pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
                }
            }
            self.buffers.tracer.swap();
            self.buffers.tracer_f16.swap();
        } else {
            stamp_skipped_pass(encoder, ts, 9);
        }

        // 3. Shared post-step: clean residual fields inside full solids (s >= 0.98)
        if self.solid_active {
            let vs = self.vel_swap_index();
            let ts_idx = self.tracer_swap_index();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cleanup-solid-pass"),
                timestamp_writes: ts_w(10),
            });
            if let Some(f16) =
                use_f16.then(|| self.solid.f16.as_ref().expect("f16 solid pipelines"))
            {
                pass.set_bind_group(0, &f16.bgs[vs][ts_idx], &[]);
                pass.set_pipeline(&f16.cleanup_vel_fields);
                pass.dispatch_workgroups(wg_vel, wg_vel, 1);
                pass.set_pipeline(&f16.cleanup_tracer);
                pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
            } else {
                pass.set_bind_group(0, &self.solid.bgs[vs][ts_idx], &[]);
                pass.set_pipeline(&self.solid.cleanup_vel_fields);
                pass.dispatch_workgroups(wg_vel, wg_vel, 1);
                pass.set_pipeline(&self.solid.cleanup_tracer);
                pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
            }
        } else {
            stamp_skipped_pass(encoder, ts, 10);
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

    /// Projects the current MAC velocity without advection or scalar updates.
    /// Used by analytical wall-projection validation and tests.
    pub fn encode_projection_only(&mut self, encoder: &mut wgpu::CommandEncoder) {
        assert_eq!(
            self.solver_mode,
            SolverMode::Incompressible,
            "projection-only requires the incompressible solver"
        );
        self.incompressible.encode_projection_only(
            encoder,
            &self.buffers,
            &self.pipelines,
            self.pressure_solver,
            self.rbgs_iters,
        );
        self.encode_reduce_with_ts(encoder, None);
        self.incompressible
            .encode_subtract_mean_p(encoder, &self.buffers, &self.pipelines, None);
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

        pass.set_bind_group(0, &self.diagnostics.reduce_params_bg, &[]);
        if self.tracer_f16 {
            pass.set_pipeline(
                self.diagnostics
                    .reduce_tracer_f16
                    .as_ref()
                    .expect("f16 reduce pipeline"),
            );
            pass.set_bind_group(
                1,
                &self
                    .diagnostics
                    .reduce_tracer_f16_bgs
                    .as_ref()
                    .expect("f16 reduce bind groups")[ts],
                &[],
            );
        } else {
            pass.set_pipeline(&self.diagnostics.reduce_tracer);
            pass.set_bind_group(1, &self.diagnostics.reduce_tracer_bgs[ts], &[]);
        }
        pass.dispatch_workgroups(self.buffers.tracer_blocks, 1, 1);

        pass.set_pipeline(&self.diagnostics.reduce_finalize);
        pass.set_bind_group(0, &self.diagnostics.reduce_params_bg, &[]);
        pass.set_bind_group(2, &self.diagnostics.reduce_finalize_bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}
