use crate::config::SolverMode;

pub const STEP_PASS_SLOTS: u32 = 13;
pub const STEP_QUERIES: u32 = STEP_PASS_SLOTS * 2;
// 0 = HDR, 1..=9 = Bloom down/up, 10 = main panel, 11 = egui, 12 = diagnostic panels,
// 13..=19 = GI bake/cascades/resolve/smooth, 20 = PIV advect compute, 21 = PIV trail render
pub const RENDER_SLOT_GI_BAKE: u32 = 13;
pub const RENDER_SLOT_GI_CASCADES: u32 = 14;
pub const RENDER_SLOT_GI_CASCADE_COUNT: u32 = 4;
pub const RENDER_SLOT_GI_RESOLVE: u32 = 18;
pub const RENDER_SLOT_GI_SMOOTH: u32 = 19;
pub const RENDER_SLOT_PIV_ADVECT: u32 = 20;
pub const RENDER_SLOT_PIV_TRAIL: u32 = 21;
pub const RENDER_PASS_SLOTS: u32 = 22;
pub const RENDER_QUERIES: u32 = RENDER_PASS_SLOTS * 2;

#[derive(Clone, Copy)]
pub struct StepTsWriter<'a> {
    query_set: &'a wgpu::QuerySet,
    base: u32,
}

impl<'a> StepTsWriter<'a> {
    pub fn compute_writes(self, pass_slot: u32) -> wgpu::ComputePassTimestampWrites<'a> {
        let idx = self.base + pass_slot * 2;
        wgpu::ComputePassTimestampWrites {
            query_set: self.query_set,
            beginning_of_pass_write_index: Some(idx),
            end_of_pass_write_index: Some(idx + 1),
        }
    }
}

#[derive(Clone, Copy)]
pub struct RenderTsWriter<'a> {
    query_set: &'a wgpu::QuerySet,
    base: u32,
}

impl<'a> RenderTsWriter<'a> {
    pub fn render_writes(self, pass_slot: u32) -> wgpu::RenderPassTimestampWrites<'a> {
        let idx = self.base + pass_slot * 2;
        wgpu::RenderPassTimestampWrites {
            query_set: self.query_set,
            beginning_of_pass_write_index: Some(idx),
            end_of_pass_write_index: Some(idx + 1),
        }
    }

    pub fn compute_writes(self, pass_slot: u32) -> wgpu::ComputePassTimestampWrites<'a> {
        let idx = self.base + pass_slot * 2;
        wgpu::ComputePassTimestampWrites {
            query_set: self.query_set,
            beginning_of_pass_write_index: Some(idx),
            end_of_pass_write_index: Some(idx + 1),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FrameTimingsMs {
    pub advect_vel: f64,
    pub forces_solid: f64,
    pub pressure: f64,
    pub advect_scalars: f64,
    pub cleanup_stats: f64,
    pub sim_total: f64,
    pub euler_rk2: f64,
    pub euler_sync: f64,
    pub render_panels_bloom: f64,
    pub ui_composite: f64,
    pub frame_total: f64,
    pub render_hdr: f64,
    pub render_bloom: f64,
    pub render_main_panel: f64,
    pub render_diag_panels: f64,
    pub render_ui: f64,
    pub render_gi: f64,
    pub render_piv: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RenderPassActivity {
    pub bloom: bool,
    pub gi: bool,
    pub piv_advect: bool,
    pub piv_trail: bool,
}

pub struct GpuProfiler {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    max_substeps: u32,
    total_queries: u32,
    timestamp_period_ns: f64,
}

impl GpuProfiler {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, max_substeps: u32) -> Self {
        let total_queries = max_substeps * STEP_QUERIES + RENDER_QUERIES;
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("gaslab-timestamp-queries"),
            ty: wgpu::QueryType::Timestamp,
            count: total_queries,
        });
        let byte_size = u64::from(total_queries) * std::mem::size_of::<u64>() as u64;
        let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaslab-timestamp-resolve"),
            size: byte_size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaslab-timestamp-staging"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            query_set,
            resolve_buf,
            staging_buf,
            max_substeps,
            total_queries,
            timestamp_period_ns: f64::from(queue.get_timestamp_period()),
        }
    }

    pub fn step_writer(&self, substep_idx: u32) -> StepTsWriter<'_> {
        assert!(substep_idx < self.max_substeps);
        StepTsWriter {
            query_set: &self.query_set,
            base: substep_idx * STEP_QUERIES,
        }
    }

    pub fn render_writer(&self) -> RenderTsWriter<'_> {
        RenderTsWriter {
            query_set: &self.query_set,
            base: self.max_substeps * STEP_QUERIES,
        }
    }

    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        let byte_size = u64::from(self.total_queries) * std::mem::size_of::<u64>() as u64;
        encoder.resolve_query_set(&self.query_set, 0..self.total_queries, &self.resolve_buf, 0);
        encoder.copy_buffer_to_buffer(&self.resolve_buf, 0, &self.staging_buf, 0, byte_size);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn read_frame_sync(
        &self,
        device: &wgpu::Device,
        substeps: u32,
        solver_mode: SolverMode,
        sources_active: bool,
        has_buoyancy: bool,
        render_activity: RenderPassActivity,
        paused_reduce: bool,
    ) -> FrameTimingsMs {
        let slice = self.staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            tx.send(res).expect("profiler channel send failed");
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv()
            .expect("profiler channel closed")
            .expect("profiler map_async failed");

        let data = slice.get_mapped_range().expect("profiler mapped range");
        let raw: &[u64] = bytemuck::cast_slice(&data);
        let out = decode_frame_timings(
            raw,
            self.timestamp_period_ns,
            self.max_substeps,
            substeps,
            solver_mode,
            sources_active,
            has_buoyancy,
            render_activity,
            paused_reduce,
        );

        drop(data);
        self.staging_buf.unmap();
        out
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_frame_timings(
    raw: &[u64],
    timestamp_period_ns: f64,
    max_substeps: u32,
    substeps: u32,
    solver_mode: SolverMode,
    sources_active: bool,
    has_buoyancy: bool,
    render_activity: RenderPassActivity,
    paused_reduce: bool,
) -> FrameTimingsMs {
    let to_ms = |slot_base: u32, pass_slot: u32| -> f64 {
        let idx = (slot_base + pass_slot * 2) as usize;
        raw[idx + 1].saturating_sub(raw[idx]) as f64 * timestamp_period_ns * 1e-6
    };

    let mut out = FrameTimingsMs::default();
    if paused_reduce {
        out.cleanup_stats = to_ms(0, 11);
    } else {
        for s in 0..substeps {
            let b = s * STEP_QUERIES;
            match solver_mode {
                SolverMode::Incompressible => {
                    let advance_solid = to_ms(b, 0);
                    let sources = if sources_active { to_ms(b, 1) } else { 0.0 };
                    let advect_vel = to_ms(b, 2);
                    let buoyancy = if has_buoyancy { to_ms(b, 3) } else { 0.0 };
                    let solid_drag = to_ms(b, 4);
                    let pre_project = to_ms(b, 5);
                    let pressure_solve = to_ms(b, 6);
                    let post_project = to_ms(b, 7);
                    let advect_temp = to_ms(b, 8);
                    let dye_bfecc = to_ms(b, 9);
                    let cleanup_solid = to_ms(b, 10);
                    let reduce_stats = to_ms(b, 11);
                    let subtract_mean = to_ms(b, 12);

                    out.advect_vel += advect_vel;
                    out.forces_solid +=
                        advance_solid + sources + buoyancy + solid_drag + pre_project;
                    out.pressure += pressure_solve + post_project + subtract_mean;
                    out.advect_scalars += advect_temp + dye_bfecc;
                    out.cleanup_stats += cleanup_solid + reduce_stats;
                }
                SolverMode::Compressible => {
                    // Slots 2,3,4,5,8,12 are not written by the compressible path;
                    // they are deliberately skipped instead of subtracting stale timestamps.
                    let advance_solid = to_ms(b, 0);
                    let sources = if sources_active { to_ms(b, 1) } else { 0.0 };
                    let euler_rk2 = to_ms(b, 6);
                    let euler_sync = to_ms(b, 7);
                    let dye_bfecc = to_ms(b, 9);
                    let cleanup_solid = to_ms(b, 10);
                    let reduce_stats = to_ms(b, 11);

                    out.forces_solid += advance_solid + sources;
                    out.euler_rk2 += euler_rk2;
                    out.euler_sync += euler_sync;
                    out.advect_scalars += dye_bfecc;
                    out.cleanup_stats += cleanup_solid + reduce_stats;
                }
            }
        }
    }
    out.sim_total = out.advect_vel
        + out.forces_solid
        + out.pressure
        + out.advect_scalars
        + out.cleanup_stats
        + out.euler_rk2
        + out.euler_sync;

    let rb = max_substeps * STEP_QUERIES;
    if render_activity.bloom {
        out.render_hdr = to_ms(rb, 0);
        for slot in 1..=9 {
            out.render_bloom += to_ms(rb, slot);
        }
    }
    if render_activity.gi {
        out.render_gi += to_ms(rb, RENDER_SLOT_GI_BAKE);
        for level in 0..RENDER_SLOT_GI_CASCADE_COUNT {
            out.render_gi += to_ms(rb, RENDER_SLOT_GI_CASCADES + level);
        }
        out.render_gi += to_ms(rb, RENDER_SLOT_GI_RESOLVE);
        out.render_gi += to_ms(rb, RENDER_SLOT_GI_SMOOTH);
    }
    if render_activity.piv_advect {
        out.render_piv += to_ms(rb, RENDER_SLOT_PIV_ADVECT);
    }
    if render_activity.piv_trail {
        out.render_piv += to_ms(rb, RENDER_SLOT_PIV_TRAIL);
    }
    out.render_main_panel = to_ms(rb, 10);
    out.ui_composite = to_ms(rb, 11);
    out.render_ui = out.ui_composite;
    out.render_diag_panels = to_ms(rb, 12);
    out.render_panels_bloom = out.render_hdr
        + out.render_bloom
        + out.render_gi
        + out.render_piv
        + out.render_main_panel
        + out.render_diag_panels;
    out.frame_total = out.sim_total + out.render_panels_bloom + out.ui_composite;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_ms(raw: &mut [u64], slot_base: u32, pass_slot: u32, ms: u64) {
        let idx = (slot_base + pass_slot * 2) as usize;
        raw[idx] = 1000;
        raw[idx + 1] = 1000 + ms;
    }

    #[test]
    fn paused_reduce_skips_stale_substep_slots() {
        let max_substeps = 2;
        let mut raw = vec![0u64; (max_substeps * STEP_QUERIES + RENDER_QUERIES) as usize];
        // Paused cleanup/stats pass lives in step slot 0, pass 11.
        set_ms(&mut raw, 0, 11, 7);
        // Stale timestamps in substep 1 must not leak into the paused total.
        for slot in 0..STEP_PASS_SLOTS {
            set_ms(&mut raw, STEP_QUERIES, slot, 50);
        }
        let rb = max_substeps * STEP_QUERIES;
        set_ms(&mut raw, rb, 10, 4);
        set_ms(&mut raw, rb, 11, 1);
        set_ms(&mut raw, rb, 12, 2);

        let out = decode_frame_timings(
            &raw,
            1e6,
            max_substeps,
            2,
            SolverMode::Incompressible,
            true,
            true,
            RenderPassActivity::default(),
            true,
        );

        assert!((out.cleanup_stats - 7.0).abs() < 1e-9);
        assert!((out.sim_total - 7.0).abs() < 1e-9);
        assert_eq!(out.advect_vel, 0.0);
        assert_eq!(out.forces_solid, 0.0);
        assert_eq!(out.pressure, 0.0);
        assert_eq!(out.advect_scalars, 0.0);
        assert_eq!(out.euler_rk2, 0.0);
        assert!((out.render_main_panel - 4.0).abs() < 1e-9);
        assert!((out.render_diag_panels - 2.0).abs() < 1e-9);
        assert!((out.ui_composite - 1.0).abs() < 1e-9);
        assert!((out.render_panels_bloom - 6.0).abs() < 1e-9);
        assert!((out.frame_total - 14.0).abs() < 1e-9);
    }

    #[test]
    fn active_frame_sums_only_enabled_passes() {
        let max_substeps = 1;
        let mut raw = vec![0u64; (max_substeps * STEP_QUERIES + RENDER_QUERIES) as usize];
        let b = 0;
        set_ms(&mut raw, b, 0, 1);
        set_ms(&mut raw, b, 2, 2);
        set_ms(&mut raw, b, 6, 3);
        set_ms(&mut raw, b, 7, 4);
        set_ms(&mut raw, b, 10, 1);
        set_ms(&mut raw, b, 11, 2);
        let rb = max_substeps * STEP_QUERIES;
        set_ms(&mut raw, rb, RENDER_SLOT_GI_BAKE, 5);
        set_ms(&mut raw, rb, RENDER_SLOT_GI_SMOOTH, 6);
        set_ms(&mut raw, rb, RENDER_SLOT_PIV_ADVECT, 2);
        set_ms(&mut raw, rb, 10, 3);
        set_ms(&mut raw, rb, 11, 1);
        set_ms(&mut raw, rb, 12, 2);
        let activity = RenderPassActivity {
            bloom: false,
            gi: true,
            piv_advect: true,
            piv_trail: false,
        };
        let out = decode_frame_timings(
            &raw,
            1e6,
            max_substeps,
            1,
            SolverMode::Incompressible,
            true,
            true,
            activity,
            false,
        );
        assert!((out.sim_total - 13.0).abs() < 1e-9);
        assert!((out.render_gi - 11.0).abs() < 1e-9);
        assert!((out.render_piv - 2.0).abs() < 1e-9);
        assert!((out.render_panels_bloom - 18.0).abs() < 1e-9);
        assert!((out.frame_total - 32.0).abs() < 1e-9);
    }
}
