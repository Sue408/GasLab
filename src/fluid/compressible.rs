use bytemuck::{Pod, Zeroable};

use crate::fluid::bounds;
use crate::fluid::emitter::EmitterPipelines;
use crate::fluid::fields::FluidBuffers;
use crate::fluid::pipelines::{
    FluidPipelines, buf_entry, make_bg, make_bgl, make_compute, make_pl, storage_entry,
    uniform_entry,
};
use crate::fluid::solid::SOLID_SDF_WGSL;
use crate::gpu::buffers::{PingPongBuffer, create_zeroed_storage_buffer};
use crate::gpu::profiler::StepTsWriter;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct EulerParamsUniform {
    vel_n: u32,
    dt_sub: f32,
    dx: f32,
    stage: u32,
    pad: u32,
    total_n: u32,
    _pad0: u32,
    _pad1: u32,
}

fn make_const_uniform(
    device: &wgpu::Device,
    label: &str,
    data: &EulerParamsUniform,
) -> wgpu::Buffer {
    let bytes = bytemuck::bytes_of(data);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: true,
    });
    buf.slice(..)
        .get_mapped_range_mut()
        .expect("mapped_at_creation uniform")
        .copy_from_slice(bytes);
    buf.unmap();
    buf
}

/// Hidden far-field stretched sponge padding (in cells per edge) outside the visible domain.
/// Active only across Outflow boundary spans so acoustic/shock waves exit seamlessly into a
/// stretched absorbing zone while Wall/Inflow boundaries remain exact at the visible canvas border.
pub fn euler_pad(vel_n: u32) -> u32 {
    (vel_n / 8).clamp(16, 32)
}

/// Resolution-scaled explicit CFL substeps & dt_sub so every allowed state stays within
/// `CFL <= bounds::CFL_MAX` while keeping the previous real-time outer step approximately.
pub fn euler_cfl_schedule(vel_n: u32) -> (u32, f32) {
    let dx = 1.0 / vel_n as f32;
    let dt_sub = bounds::CFL_MAX / bounds::MAX_WAVE_SPEED * dx;
    let substeps = match vel_n {
        0..=64 => 6,
        65..=128 => 10,
        129..=256 => 12,
        _ => 16,
    };
    (substeps, dt_sub)
}

/// Independent 2D Reactive Compressible Ideal-Gas Euler solver (MUSCL + HLLC + SSP-RK2 + Chemistry).
/// Owns conserved state buffers U = (rho, rho*u, rho*v, E) and species (rho*Y_fuel, burn_rate),
/// syncing derived primitive fields back into shared `FluidBuffers` so rendering, tracer advection,
/// and diagnostics work seamlessly.
pub struct CompressibleSolver {
    pub conserved: PingPongBuffer,
    pub species: PingPongBuffer,
    _mid: wgpu::Buffer,
    _species_mid: wgpu::Buffer,
    initialized: bool,
    substeps: u32,
    vel_n: u32,
    pad: u32,
    total_n: u32,
    dt_sub: f32,
    clamp_counts: wgpu::Buffer,
    rk2_pipe: wgpu::ComputePipeline,
    reset_pipe: wgpu::ComputePipeline,
    clear_species_pipe: wgpu::ComputePipeline,
    sources_pipe: wgpu::ComputePipeline,
    emitters_pipe: wgpu::ComputePipeline,
    sync_pipe: wgpu::ComputePipeline,
    rk2_stage0_bgs: [wgpu::BindGroup; 2],
    rk2_stage1_bgs: [wgpu::BindGroup; 2],
    reset_bgs: [wgpu::BindGroup; 2],
    sources_bgs: [wgpu::BindGroup; 2],
    emitters_bgs: [wgpu::BindGroup; 2],
    sync_bgs: [[wgpu::BindGroup; 2]; 2], // [euler_swap][vel_swap]
}

impl CompressibleSolver {
    pub fn new(
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        source_buf: &wgpu::Buffer,
        solid_buf: &wgpu::Buffer,
        bc_buf: &wgpu::Buffer,
        emitter_buf: &wgpu::Buffer,
    ) -> Self {
        let vel_n = buffers.dims.vel_n;
        let pad = euler_pad(vel_n);
        let total_n = vel_n + 2 * pad;
        let total_cells = (total_n as usize) * (total_n as usize);
        let dx = buffers.dims.dx();
        let (substeps, dt_sub) = euler_cfl_schedule(vel_n);
        let cell_bytes = total_cells as u64 * std::mem::size_of::<[f32; 4]>() as u64;
        let sp_bytes = total_cells as u64 * std::mem::size_of::<[f32; 2]>() as u64;
        let empty = wgpu::BufferUsages::empty();
        // [rho clamps, pressure/temperature clamps, velocity clamps]
        let clamp_counts = create_zeroed_storage_buffer(
            device,
            "euler-clamp-counts",
            3 * std::mem::size_of::<u32>() as u64,
            empty,
        );

        let conserved = PingPongBuffer::new(device, "euler-conserved", cell_bytes, empty);
        let species = PingPongBuffer::new(device, "euler-species", sp_bytes, empty);
        let mid = create_zeroed_storage_buffer(device, "euler-mid", cell_bytes, empty);
        let species_mid =
            create_zeroed_storage_buffer(device, "euler-species-mid", sp_bytes, empty);

        let params_s0 = make_const_uniform(
            device,
            "euler-params-s0",
            &EulerParamsUniform {
                vel_n,
                dt_sub,
                dx,
                stage: 0,
                pad,
                total_n,
                _pad0: 0,
                _pad1: 0,
            },
        );
        let params_s1 = make_const_uniform(
            device,
            "euler-params-s1",
            &EulerParamsUniform {
                vel_n,
                dt_sub,
                dx,
                stage: 1,
                pad,
                total_n,
                _pad0: 0,
                _pad1: 0,
            },
        );

        let src = format!(
            "{SOLID_SDF_WGSL}\n{}",
            crate::fluid::emitter::inject_mod_wgsl(&bounds::inject_wgsl(include_str!(
                "shaders/compressible.wgsl"
            )))
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("compressible-shader"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });

        let rk2_bgl = make_bgl(
            device,
            "euler-rk2-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, true),
                uniform_entry(5),
                uniform_entry(6),
                storage_entry(7, true),
                storage_entry(8, true),
                storage_entry(9, false),
                storage_entry(10, false),
            ],
        );
        let rk2_pl = make_pl(device, "euler-rk2-pl", &[Some(&rk2_bgl)]);
        let rk2_pipe = make_compute(device, "euler-rk2", &rk2_pl, &module, "euler_rk2_stage");

        let reset_bgl = make_bgl(
            device,
            "euler-reset-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(4, false),
            ],
        );
        let reset_pl = make_pl(device, "euler-reset-pl", &[Some(&reset_bgl)]);
        let reset_pipe = make_compute(
            device,
            "euler-reset",
            &reset_pl,
            &module,
            "euler_reset_ambient",
        );
        let clear_species_pipe = make_compute(
            device,
            "euler-clear-species",
            &reset_pl,
            &module,
            "euler_clear_species",
        );

        let src_bgl = make_bgl(
            device,
            "euler-src-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, true),
                uniform_entry(3),
                storage_entry(4, false),
                storage_entry(10, false),
            ],
        );
        let src_pl = make_pl(device, "euler-src-pl", &[Some(&src_bgl)]);
        let sources_pipe = make_compute(
            device,
            "euler-sources",
            &src_pl,
            &module,
            "euler_apply_sources",
        );
        let emitters_pipe = make_compute(
            device,
            "euler-emitters",
            &src_pl,
            &module,
            "euler_apply_emitters",
        );

        let sync_bgl = make_bgl(
            device,
            "euler-sync-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, true),
            ],
        );
        let sync_pl = make_pl(device, "euler-sync-pl", &[Some(&sync_bgl)]);
        let sync_pipe = make_compute(device, "euler-sync", &sync_pl, &module, "euler_sync_fields");

        let c_pair = [&conserved.a, &conserved.b];
        let sp_pair = [&species.a, &species.b];
        let u_pair = [&buffers.u.a, &buffers.u.b];
        let v_pair = [&buffers.v.a, &buffers.v.b];
        let temp_pair = [&buffers.temperature.a, &buffers.temperature.b];

        let rk2_stage0_bgs = std::array::from_fn(|es| {
            make_bg(
                device,
                "euler-rk2-s0-bg",
                &rk2_bgl,
                &[
                    buf_entry(0, &params_s0),
                    buf_entry(1, c_pair[es]),
                    buf_entry(2, c_pair[es]),
                    buf_entry(3, &mid),
                    buf_entry(4, &buffers.solid_fraction),
                    buf_entry(5, bc_buf),
                    buf_entry(6, solid_buf),
                    buf_entry(7, sp_pair[es]),
                    buf_entry(8, sp_pair[es]),
                    buf_entry(9, &species_mid),
                    buf_entry(10, &clamp_counts),
                ],
            )
        });
        let rk2_stage1_bgs = std::array::from_fn(|es| {
            make_bg(
                device,
                "euler-rk2-s1-bg",
                &rk2_bgl,
                &[
                    buf_entry(0, &params_s1),
                    buf_entry(1, c_pair[es]),
                    buf_entry(2, &mid),
                    buf_entry(3, c_pair[1 - es]),
                    buf_entry(4, &buffers.solid_fraction),
                    buf_entry(5, bc_buf),
                    buf_entry(6, solid_buf),
                    buf_entry(7, sp_pair[es]),
                    buf_entry(8, &species_mid),
                    buf_entry(9, sp_pair[1 - es]),
                    buf_entry(10, &clamp_counts),
                ],
            )
        });
        let reset_bgs = std::array::from_fn(|es| {
            make_bg(
                device,
                "euler-reset-bg",
                &reset_bgl,
                &[
                    buf_entry(0, &params_s0),
                    buf_entry(1, c_pair[es]),
                    buf_entry(4, sp_pair[es]),
                ],
            )
        });
        let sources_bgs = std::array::from_fn(|es| {
            make_bg(
                device,
                "euler-sources-bg",
                &src_bgl,
                &[
                    buf_entry(0, &params_s0),
                    buf_entry(1, c_pair[es]),
                    buf_entry(2, &buffers.solid_fraction),
                    buf_entry(3, source_buf),
                    buf_entry(4, sp_pair[es]),
                    buf_entry(10, &clamp_counts),
                ],
            )
        });
        let emitters_bgs = std::array::from_fn(|es| {
            make_bg(
                device,
                "euler-emitters-bg",
                &src_bgl,
                &[
                    buf_entry(0, &params_s0),
                    buf_entry(1, c_pair[es]),
                    buf_entry(2, &buffers.solid_fraction),
                    buf_entry(3, emitter_buf),
                    buf_entry(4, sp_pair[es]),
                    buf_entry(10, &clamp_counts),
                ],
            )
        });
        let sync_bgs = std::array::from_fn(|es| {
            std::array::from_fn(|vs| {
                make_bg(
                    device,
                    "euler-sync-bg",
                    &sync_bgl,
                    &[
                        buf_entry(0, &params_s0),
                        buf_entry(1, c_pair[es]),
                        buf_entry(2, &buffers.solid_fraction),
                        buf_entry(3, u_pair[vs]),
                        buf_entry(4, v_pair[vs]),
                        buf_entry(5, &buffers.p),
                        buf_entry(6, temp_pair[vs]),
                        buf_entry(7, sp_pair[es]),
                    ],
                )
            })
        });

        Self {
            conserved,
            species,
            _mid: mid,
            _species_mid: species_mid,
            initialized: false,
            substeps,
            vel_n,
            pad,
            total_n,
            dt_sub,
            clamp_counts,
            rk2_pipe,
            reset_pipe,
            clear_species_pipe,
            sources_pipe,
            emitters_pipe,
            sync_pipe,
            rk2_stage0_bgs,
            rk2_stage1_bgs,
            reset_bgs,
            sources_bgs,
            emitters_bgs,
            sync_bgs,
        }
    }

    pub fn schedule(&self) -> (u32, f32) {
        (self.substeps, self.dt_sub)
    }

    pub fn total_cells(&self) -> usize {
        (self.total_n as usize) * (self.total_n as usize)
    }

    pub fn clamp_counts_buffer(&self) -> &wgpu::Buffer {
        &self.clamp_counts
    }

    /// Pack a `vel_n * vel_n` visible grid into the padded `(vel_n + 2*pad)^2` layout,
    /// clamping edge states into the hidden sponge border for seamless initialization.
    pub fn pack_visible<T: Copy>(&self, visible: &[T]) -> Vec<T> {
        let n = self.vel_n as usize;
        let pad = self.pad as usize;
        let tn = self.total_n as usize;
        assert_eq!(visible.len(), n * n);
        let mut out = Vec::with_capacity(tn * tn);
        for gy in 0..tn {
            let j = gy.saturating_sub(pad).min(n - 1);
            for gx in 0..tn {
                let i = gx.saturating_sub(pad).min(n - 1);
                out.push(visible[j * n + i]);
            }
        }
        out
    }

    pub fn pack_visible_conserved(&self, visible: &[[f32; 4]]) -> Vec<[f32; 4]> {
        self.pack_visible(visible)
    }

    /// Extract the central `vel_n * vel_n` visible slice from a padded buffer readback.
    pub fn unpack_visible<T: Copy>(&self, padded: &[T]) -> Vec<T> {
        let n = self.vel_n as usize;
        let pad = self.pad as usize;
        let tn = self.total_n as usize;
        assert_eq!(padded.len(), tn * tn);
        let mut out = Vec::with_capacity(n * n);
        for j in 0..n {
            let row = (j + pad) * tn + pad;
            out.extend_from_slice(&padded[row..row + n]);
        }
        out
    }

    pub fn outer_dt(&self) -> f32 {
        self.substeps as f32 * self.dt_sub
    }

    pub fn encode_reset_ambient(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.clamp_counts, 0, None);
        let wg = self.total_n.div_ceil(16);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("euler-reset-ambient"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.reset_pipe);
        for bg in &self.reset_bgs {
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(wg, wg, 1);
        }
        self.initialized = true;
    }

    pub fn encode_clear_species(&self, encoder: &mut wgpu::CommandEncoder) {
        let wg = self.total_n.div_ceil(16);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("euler-clear-species"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.clear_species_pipe);
        for bg in &self.reset_bgs {
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(wg, wg, 1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_flow_step(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &FluidBuffers,
        pipelines: &FluidPipelines,
        emitters: &EmitterPipelines,
        has_source: bool,
        source_mode: u32,
        has_emitters: bool,
        emitter_euler: bool,
        emitter_tracer: bool,
        tracer_f16: bool,
        ts: Option<StepTsWriter<'_>>,
    ) {
        if !self.initialized {
            self.encode_reset_ambient(encoder);
        }
        let wg_vel = self.vel_n.div_ceil(16);
        let wg_total = self.total_n.div_ceil(16);
        let wg_tracer = buffers.dims.tracer_n.div_ceil(16);
        let vs = usize::from(buffers.u.is_swapped());
        let ts_idx = usize::from(buffers.tracer.is_swapped());
        let ts_w = |slot: u32| ts.map(|t| t.compute_writes(slot));

        // 1. Apply mouse sources & persistent emitters (Euler flow + shared OKLab smoke)
        if has_source || has_emitters {
            let es = usize::from(self.conserved.is_swapped());
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("euler-sources-pass"),
                timestamp_writes: ts_w(1),
            });
            if has_source && (3..=8).contains(&source_mode) {
                pass.set_pipeline(&self.sources_pipe);
                pass.set_bind_group(0, &self.sources_bgs[es], &[]);
                pass.dispatch_workgroups(wg_vel, wg_vel, 1);
            }
            if has_source && matches!(source_mode, 1 | 2) {
                if tracer_f16 {
                    let src = pipelines
                        .sources_f16
                        .as_ref()
                        .expect("f16 source pipelines");
                    pass.set_bind_group(0, &src.bgs[vs][ts_idx], &[]);
                    pass.set_pipeline(&src.apply_tracer_sources);
                } else {
                    pass.set_bind_group(0, &pipelines.sources_bgs[vs][ts_idx], &[]);
                    pass.set_pipeline(&pipelines.apply_tracer_sources);
                }
                pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
            }
            if has_emitters && emitter_euler {
                pass.set_pipeline(&self.emitters_pipe);
                pass.set_bind_group(0, &self.emitters_bgs[es], &[]);
                pass.dispatch_workgroups(wg_vel, wg_vel, 1);
            }
            if has_emitters && emitter_tracer {
                if tracer_f16 {
                    let em = emitters.f16.as_ref().expect("f16 emitter pipelines");
                    pass.set_bind_group(0, &em.bgs[vs][ts_idx], &[]);
                    pass.set_pipeline(&em.apply_tracer);
                } else {
                    pass.set_bind_group(0, &emitters.bgs[vs][ts_idx], &[]);
                    pass.set_pipeline(&emitters.apply_tracer);
                }
                pass.dispatch_workgroups(wg_tracer, wg_tracer, 1);
            }
        }

        // 2. Explicit SSP-RK2 MUSCL-HLLC substeps
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("euler-rk2-pass"),
                timestamp_writes: ts_w(6),
            });
            pass.set_pipeline(&self.rk2_pipe);
            for _ in 0..self.substeps {
                let es = usize::from(self.conserved.is_swapped());
                pass.set_bind_group(0, &self.rk2_stage0_bgs[es], &[]);
                pass.dispatch_workgroups(wg_total, wg_total, 1);
                pass.set_bind_group(0, &self.rk2_stage1_bgs[es], &[]);
                pass.dispatch_workgroups(wg_total, wg_total, 1);
                self.conserved.swap();
                self.species.swap();
            }
        }

        // 3. Sync derived (u, v, p, T/rho/Mach) to shared buffers + compute vorticity
        {
            let es = usize::from(self.conserved.is_swapped());
            let wg_faces = (self.vel_n + 1).div_ceil(16);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("euler-sync-pass"),
                timestamp_writes: ts_w(7),
            });
            pass.set_pipeline(&self.sync_pipe);
            pass.set_bind_group(0, &self.sync_bgs[es][vs], &[]);
            pass.dispatch_workgroups(wg_faces, wg_faces, 1);

            pass.set_bind_group(0, &pipelines.project_bgs[vs], &[]);
            pass.set_pipeline(&pipelines.compute_vorticity);
            pass.dispatch_workgroups(wg_vel, wg_vel, 1);
        }
    }
}
