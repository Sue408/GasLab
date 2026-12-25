pub mod boundary;
pub mod bounds;
mod compressible;
mod diagnostics;
pub mod emitter;
pub mod fields;
pub mod forces;
mod incompressible;
pub mod multigrid;
mod pipelines;
pub mod rigid_body;
pub mod solid;
mod step;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_bc;
#[cfg(test)]
mod tests_bounds;
#[cfg(test)]
mod tests_compressible;
#[cfg(test)]
mod tests_emitter;
#[cfg(test)]
mod tests_extra;
#[cfg(test)]
mod tests_m1;
#[cfg(test)]
mod tests_m2;
#[cfg(test)]
mod tests_mg;
#[cfg(test)]
mod tests_solid;
#[cfg(test)]
mod tests_u4;
mod thermal;
pub(crate) mod tracer_f16;
mod uniforms;

use crate::config::{FIXED_DT, PressureSolverKind, SolverMode};
use boundary::{BoundaryConfig, BoundaryUniform};
use compressible::CompressibleSolver;
use diagnostics::{DiagnosticsPipelines, StatsReadback};
use emitter::{EmitterPipelines, EmitterUniform};
use fields::{FluidBuffers, GridDims, SimParamsUniform, SimStats, SourceUniform};
use forces::{ForceBalance, SolidForceGpu};
use incompressible::IncompressibleSolver;
use pipelines::FluidPipelines;
use solid::{SolidPipelines, SolidUniform};

pub const DEFAULT_RBGS_ITERS: u32 = 64;

/// Single-source symmetric sampling library injected into scalar advection shaders.
pub const SYM_SAMPLE_WGSL: &str = include_str!("shaders/sym_sample.wgsl");

pub(crate) fn with_sym_sample(src: &str) -> String {
    assert!(
        src.contains("// __SYM_SAMPLE__"),
        "shader is missing // __SYM_SAMPLE__ marker"
    );
    src.replacen("// __SYM_SAMPLE__", SYM_SAMPLE_WGSL, 1)
}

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
    emitter_vel: bool,
    emitter_tracer: bool,
    emitter_temp: bool,
    emitter_euler: bool,
    source_mode: u32,
    solid_active: bool,
    solid_shape_count: u32,
    readback: StatsReadback,
    forces: ForceBalance,
    pub solver_mode: SolverMode,
    pub pressure_solver: PressureSolverKind,
    pub rbgs_iters: u32,
    pub viscosity: f32,
    pub probe_uv: [f32; 2],
    pub boundary: BoundaryConfig,
    pub domain_m: f32,
    pub diff_substeps: u32,
    pub tracer_single_pass: bool,
    pub tracer_f16: bool,
    f16_converter: Option<tracer_f16::TracerF16Converter>,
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
        let forces = ForceBalance::new(device, &buffers, &solid_uniform_buf);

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
        let diagnostics = DiagnosticsPipelines::new(
            device,
            &buffers,
            &params_buf,
            compressible.clamp_counts_buffer(),
        );
        let solid = SolidPipelines::new(device, &buffers, &solid_uniform_buf);
        let emitters = EmitterPipelines::new(device, &buffers, &params_buf, &emitter_uniform_buf);
        let f16_converter = tracer_f16::TracerF16Converter::new(device, &buffers);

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
            emitter_vel: false,
            emitter_tracer: false,
            emitter_temp: false,
            emitter_euler: false,
            source_mode: 0,
            solid_active: false,
            solid_shape_count: 0,
            readback,
            forces,
            solver_mode: SolverMode::Incompressible,
            pressure_solver: PressureSolverKind::Multigrid,
            rbgs_iters: DEFAULT_RBGS_ITERS,
            viscosity: 0.0,
            probe_uv: [-1.0, -1.0],
            boundary: BoundaryConfig::closed(),
            domain_m: 1.0,
            diff_substeps: 2,
            tracer_single_pass: false,
            tracer_f16: false,
            f16_converter,
        }
    }

    /// Time advanced by one outer encode_step (physical seconds for Low-Mach, acoustic time for Supersonic).
    pub fn step_dt(&self) -> f32 {
        match self.solver_mode {
            SolverMode::Incompressible => FIXED_DT,
            SolverMode::Compressible => self.compressible.outer_dt(),
        }
    }

    pub fn f16_supported(&self) -> bool {
        self.f16_converter.is_some()
    }

    /// Whether the per-step unified source/emitter pass has work in the current solver mode.
    pub fn sources_pass_active(&self, has_source: bool) -> bool {
        match self.solver_mode {
            SolverMode::Incompressible => {
                has_source || self.emitter_vel || self.emitter_tracer || self.emitter_temp
            }
            SolverMode::Compressible => has_source || self.emitter_euler || self.emitter_tracer,
        }
    }

    /// Switches the passive visual tracer storage between f32 and f16, converting the live field.
    pub fn set_tracer_f16(&mut self, encoder: &mut wgpu::CommandEncoder, enabled: bool) {
        if self.tracer_f16 == enabled {
            return;
        }
        let Some(converter) = &self.f16_converter else {
            panic!("f16 tracer storage requested without device SHADER_F16 support");
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tracer-f16-convert-pass"),
                timestamp_writes: None,
            });
            converter.encode(
                &mut pass,
                self.tracer_swap_index(),
                enabled,
                self.buffers.dims.tracer_cells() as u32,
            );
        }
        self.tracer_f16 = enabled;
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

    pub fn compressible_total_cells(&self) -> usize {
        self.compressible.total_cells()
    }

    pub(crate) fn compressible_species(&self) -> Option<&wgpu::Buffer> {
        (self.solver_mode == SolverMode::Compressible).then(|| self.compressible.species.read())
    }

    pub(crate) fn pack_compressible_species(&self, visible: &[[f32; 2]]) -> Vec<[f32; 2]> {
        self.compressible.pack_visible(visible)
    }

    pub fn pack_compressible_conserved(&self, visible: &[[f32; 4]]) -> Vec<[f32; 4]> {
        self.compressible.pack_visible_conserved(visible)
    }

    pub fn unpack_compressible_visible<T: Copy>(&self, padded: &[T]) -> Vec<T> {
        self.compressible.unpack_visible(padded)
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

    pub fn take_solid_forces(&mut self) -> &[SolidForceGpu] {
        self.forces.take()
    }

    pub fn cached_solid_force(&self, idx: usize) -> Option<SolidForceGpu> {
        self.forces.cached_force(idx)
    }

    pub fn take_solid_force_error(&mut self) -> Option<&'static str> {
        self.forces.take_error()
    }

    pub fn clear_tracer(&self, encoder: &mut wgpu::CommandEncoder) {
        self.buffers.clear_tracer(encoder);
        if self.solver_mode == SolverMode::Incompressible {
            self.incompressible.clear_channel(
                encoder,
                self.buffers.dims.vel_n,
                self.vel_swap_index(),
                thermal::ThermalClearKind::Fuel,
            );
        } else {
            self.compressible.encode_clear_species(encoder);
        }
    }

    pub fn clear_flow(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.buffers.clear_flow(encoder);
        if self.solver_mode == SolverMode::Incompressible {
            self.incompressible.clear_channel(
                encoder,
                self.buffers.dims.vel_n,
                self.vel_swap_index(),
                thermal::ThermalClearKind::BurnRate,
            );
        }
        self.compressible.encode_reset_ambient(encoder);
    }

    pub fn clear_temperature(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.solver_mode == SolverMode::Incompressible {
            self.incompressible.clear_channel(
                encoder,
                self.buffers.dims.vel_n,
                self.vel_swap_index(),
                thermal::ThermalClearKind::Temp,
            );
        } else {
            self.buffers.clear_flow(encoder);
            self.buffers.clear_temperature(encoder);
            self.compressible.encode_reset_ambient(encoder);
        }
    }

    pub fn clear_solids(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.buffers.clear_solids(encoder);
        self.solid_active = false;
        self.solid_shape_count = 0;
        self.forces.clear_cached();
    }

    pub fn reset(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.buffers.clear_all(encoder);
        self.compressible.encode_reset_ambient(encoder);
        self.readback.cached = SimStats::default();
        self.forces.clear_cached();
        self.solid_active = false;
        self.solid_shape_count = 0;
    }

    pub fn schedule_stats_copy(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.solid_shape_count > 0 {
            self.forces
                .encode(encoder, self.vel_swap_index(), self.solid_shape_count);
            self.forces.schedule_copy(encoder);
        }
        self.readback.schedule_copy(encoder, &self.buffers.stats);
    }

    pub fn begin_stats_map(&mut self) {
        self.readback.begin_map();
        self.forces.begin_map();
    }

    pub fn poll_stats(&mut self, device: &wgpu::Device) {
        self.readback.poll(device);
        self.forces.poll(device);
    }
}
