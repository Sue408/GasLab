use crate::fluid::fields::FluidBuffers;
use crate::fluid::pipelines::{
    buf_entry, make_bg, make_bgl, make_compute, make_pl, make_wgsl, storage_entry, uniform_entry,
};

pub struct DiagnosticsPipelines {
    pub reduce_vel: wgpu::ComputePipeline,
    pub reduce_tracer: wgpu::ComputePipeline,
    pub reduce_finalize: wgpu::ComputePipeline,
    pub reduce_params_bg: wgpu::BindGroup,
    pub reduce_vel_bgs: [wgpu::BindGroup; 2],
    pub reduce_tracer_bgs: [wgpu::BindGroup; 2],
    pub reduce_finalize_bg: wgpu::BindGroup,
}

impl DiagnosticsPipelines {
    pub fn new(device: &wgpu::Device, buffers: &FluidBuffers, params_buf: &wgpu::Buffer) -> Self {
        let u_pair = [&buffers.u.a, &buffers.u.b];
        let v_pair = [&buffers.v.a, &buffers.v.b];
        let temp_pair = [&buffers.temperature.a, &buffers.temperature.b];
        let t_pair = [&buffers.tracer.a, &buffers.tracer.b];
        let solid = &buffers.solid_fraction;

        let reduce_mod = make_wgsl(device, "reduce-shader", include_str!("shaders/reduce.wgsl"));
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
        let reduce_finalize_bg = make_bg(
            device,
            "reduce-finalize-bg",
            &finalize_bgl,
            &[
                buf_entry(0, &buffers.vel_partials),
                buf_entry(1, &buffers.tracer_partials),
                buf_entry(2, &buffers.stats),
            ],
        );

        Self {
            reduce_vel,
            reduce_tracer,
            reduce_finalize,
            reduce_params_bg,
            reduce_vel_bgs,
            reduce_tracer_bgs,
            reduce_finalize_bg,
        }
    }
}
