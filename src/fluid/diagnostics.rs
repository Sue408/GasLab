use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

use crate::fluid::fields::{FluidBuffers, SimStats};
use crate::fluid::pipelines::{
    buf_entry, make_bg, make_bgl, make_compute, make_pl, make_wgsl, storage_entry, uniform_entry,
};

const MAP_PENDING: u8 = 0;
const MAP_OK: u8 = 1;
const MAP_ERR: u8 = 2;

enum ReadbackState {
    Idle,
    Copied,
    Mapping(Arc<AtomicU8>),
}

pub struct StatsReadback {
    staging: wgpu::Buffer,
    state: ReadbackState,
    pub cached: SimStats,
}

impl StatsReadback {
    pub fn new(device: &wgpu::Device) -> Self {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats-staging"),
            size: std::mem::size_of::<SimStats>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            staging,
            state: ReadbackState::Idle,
            cached: SimStats::default(),
        }
    }

    pub fn schedule_copy(&mut self, encoder: &mut wgpu::CommandEncoder, stats_buf: &wgpu::Buffer) {
        if matches!(self.state, ReadbackState::Idle | ReadbackState::Copied) {
            encoder.copy_buffer_to_buffer(
                stats_buf,
                0,
                &self.staging,
                0,
                std::mem::size_of::<SimStats>() as u64,
            );
            self.state = ReadbackState::Copied;
        }
    }

    pub fn begin_map(&mut self) {
        if matches!(self.state, ReadbackState::Copied) {
            let status = Arc::new(AtomicU8::new(MAP_PENDING));
            let flag = status.clone();
            self.staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    flag.store(
                        if res.is_ok() { MAP_OK } else { MAP_ERR },
                        Ordering::Release,
                    );
                });
            self.state = ReadbackState::Mapping(status);
        }
    }

    pub fn poll(&mut self, device: &wgpu::Device) {
        let _ = device.poll(wgpu::PollType::Poll);
        let status = match &self.state {
            ReadbackState::Mapping(status) => status.load(Ordering::Acquire),
            _ => MAP_PENDING,
        };
        match status {
            MAP_OK => {
                {
                    let view = self
                        .staging
                        .slice(..)
                        .get_mapped_range()
                        .expect("failed to map stats staging range");
                    self.cached = *bytemuck::from_bytes::<SimStats>(&view);
                }
                self.staging.unmap();
                self.state = ReadbackState::Idle;
            }
            MAP_ERR => {
                self.state = ReadbackState::Idle;
                panic!("SimStats staging map_async failed");
            }
            MAP_PENDING => {}
            _ => unreachable!(),
        }
    }
}

pub struct DiagnosticsPipelines {
    pub reduce_vel: wgpu::ComputePipeline,
    pub reduce_tracer: wgpu::ComputePipeline,
    pub reduce_tracer_f16: Option<wgpu::ComputePipeline>,
    pub reduce_finalize: wgpu::ComputePipeline,
    pub reduce_params_bg: wgpu::BindGroup,
    pub reduce_vel_bgs: [wgpu::BindGroup; 2],
    pub reduce_tracer_bgs: [wgpu::BindGroup; 2],
    pub reduce_tracer_f16_bgs: Option<[wgpu::BindGroup; 2]>,
    pub reduce_finalize_bg: wgpu::BindGroup,
}

impl DiagnosticsPipelines {
    pub fn new(
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        params_buf: &wgpu::Buffer,
        clamp_counts: &wgpu::Buffer,
    ) -> Self {
        let u_pair = [&buffers.u.a, &buffers.u.b];
        let v_pair = [&buffers.v.a, &buffers.v.b];
        let temp_pair = [&buffers.temperature.a, &buffers.temperature.b];
        let t_pair = [&buffers.tracer.a, &buffers.tracer.b];
        let solid = &buffers.solid_fraction;

        let reduce_mod = make_wgsl(
            device,
            "reduce-shader",
            &crate::fluid::tracer_f16::reduce_shader(false),
        );
        let params_bgl = make_bgl(device, "reduce-params-bgl", &[uniform_entry(0)]);
        let vel_bgl = make_bgl(
            device,
            "reduce-vel-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
                storage_entry(7, true),
            ],
        );
        let tracer_bgl = make_bgl(
            device,
            "reduce-tracer-bgl",
            &[storage_entry(0, true), storage_entry(1, false)],
        );
        let finalize_bgl = make_bgl(
            device,
            "reduce-finalize-bgl",
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
            ],
        );

        let vel_pl = make_pl(device, "reduce-vel-pl", &[Some(&vel_bgl)]);
        let tracer_pl = make_pl(
            device,
            "reduce-tracer-pl",
            &[Some(&params_bgl), Some(&tracer_bgl)],
        );
        let finalize_pl = make_pl(
            device,
            "reduce-finalize-pl",
            &[Some(&params_bgl), None, Some(&finalize_bgl)],
        );

        let reduce_vel = make_compute(
            device,
            "reduce-vel",
            &vel_pl,
            &reduce_mod,
            "reduce_vel_pass1",
        );
        let reduce_tracer = make_compute(
            device,
            "reduce-tracer",
            &tracer_pl,
            &reduce_mod,
            "reduce_tracer_pass1",
        );
        let reduce_finalize = make_compute(
            device,
            "reduce-finalize",
            &finalize_pl,
            &reduce_mod,
            "reduce_finalize",
        );

        let reduce_params_bg = make_bg(
            device,
            "reduce-params-bg",
            &params_bgl,
            &[buf_entry(0, params_buf)],
        );
        let reduce_vel_bgs = std::array::from_fn(|vs| {
            make_bg(
                device,
                "reduce-vel-bg",
                &vel_bgl,
                &[
                    buf_entry(0, params_buf),
                    buf_entry(1, u_pair[vs]),
                    buf_entry(2, v_pair[vs]),
                    buf_entry(3, &buffers.p),
                    buf_entry(4, &buffers.omega),
                    buf_entry(5, temp_pair[vs]),
                    buf_entry(6, &buffers.vel_partials),
                    buf_entry(7, solid),
                ],
            )
        });
        let reduce_tracer_bgs = std::array::from_fn(|ts| {
            make_bg(
                device,
                "reduce-tracer-bg",
                &tracer_bgl,
                &[
                    buf_entry(0, t_pair[ts]),
                    buf_entry(1, &buffers.tracer_partials),
                ],
            )
        });
        let (reduce_tracer_f16, reduce_tracer_f16_bgs) =
            if device.features().contains(wgpu::Features::SHADER_F16) {
                let module = make_wgsl(
                    device,
                    "reduce-f16-shader",
                    &crate::fluid::tracer_f16::reduce_shader(true),
                );
                let pipe = make_compute(
                    device,
                    "reduce-tracer-f16",
                    &tracer_pl,
                    &module,
                    "reduce_tracer_pass1",
                );
                let t16_pair = [&buffers.tracer_f16.a, &buffers.tracer_f16.b];
                let bgs = std::array::from_fn(|ts| {
                    make_bg(
                        device,
                        "reduce-tracer-f16-bg",
                        &tracer_bgl,
                        &[
                            buf_entry(0, t16_pair[ts]),
                            buf_entry(1, &buffers.tracer_partials),
                        ],
                    )
                });
                (Some(pipe), Some(bgs))
            } else {
                (None, None)
            };
        let reduce_finalize_bg = make_bg(
            device,
            "reduce-finalize-bg",
            &finalize_bgl,
            &[
                buf_entry(0, &buffers.vel_partials),
                buf_entry(1, &buffers.tracer_partials),
                buf_entry(2, &buffers.stats),
                buf_entry(3, clamp_counts),
            ],
        );

        Self {
            reduce_vel,
            reduce_tracer,
            reduce_tracer_f16,
            reduce_finalize,
            reduce_params_bg,
            reduce_vel_bgs,
            reduce_tracer_bgs,
            reduce_tracer_f16_bgs,
            reduce_finalize_bg,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::create_headless_device;

    fn stats_buffer(device: &wgpu::Device) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats-state-test"),
            size: std::mem::size_of::<SimStats>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn wait_until_idle(rb: &mut StatsReadback, device: &wgpu::Device) {
        for _ in 0..200 {
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            rb.poll(device);
            if matches!(rb.state, ReadbackState::Idle) {
                return;
            }
        }
        panic!("stats readback did not return to Idle");
    }

    #[test]
    fn stats_readback_cycles_states_and_ignores_overlapping_schedule() {
        let (device, queue) = create_headless_device();
        let mut rb = StatsReadback::new(&device);
        let buf = stats_buffer(&device);

        // begin_map in Idle is a no-op.
        rb.begin_map();
        assert!(matches!(rb.state, ReadbackState::Idle));

        let first = SimStats {
            max_speed: 1.25,
            ..Default::default()
        };
        queue.write_buffer(&buf, 0, bytemuck::bytes_of(&first));
        let mut enc = device.create_command_encoder(&Default::default());
        rb.schedule_copy(&mut enc, &buf);
        assert!(matches!(rb.state, ReadbackState::Copied));
        queue.submit(std::iter::once(enc.finish()));
        rb.begin_map();
        assert!(matches!(rb.state, ReadbackState::Mapping(_)));

        // A copy scheduled while mapping is already pending must be ignored.
        let mut enc = device.create_command_encoder(&Default::default());
        rb.schedule_copy(&mut enc, &buf);
        assert!(matches!(rb.state, ReadbackState::Mapping(_)));
        wait_until_idle(&mut rb, &device);
        assert!((rb.cached.max_speed - 1.25).abs() < 1e-6);

        // Next cycle picks up the updated buffer and returns to Idle again.
        let second = SimStats {
            max_speed: 2.5,
            ..Default::default()
        };
        queue.write_buffer(&buf, 0, bytemuck::bytes_of(&second));
        let mut enc = device.create_command_encoder(&Default::default());
        rb.schedule_copy(&mut enc, &buf);
        queue.submit(std::iter::once(enc.finish()));
        rb.begin_map();
        wait_until_idle(&mut rb, &device);
        assert!((rb.cached.max_speed - 2.5).abs() < 1e-6);

        // Polling while Idle keeps the cached value.
        rb.poll(&device);
        assert!(matches!(rb.state, ReadbackState::Idle));
        assert!((rb.cached.max_speed - 2.5).abs() < 1e-6);
    }

    #[test]
    fn stats_readback_map_failure_resets_state_and_panics() {
        let (device, _queue) = create_headless_device();
        let mut rb = StatsReadback::new(&device);
        rb.state = ReadbackState::Mapping(Arc::new(AtomicU8::new(MAP_ERR)));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            rb.poll(&device);
        }));
        assert!(result.is_err());
        assert!(matches!(rb.state, ReadbackState::Idle));
    }
}
