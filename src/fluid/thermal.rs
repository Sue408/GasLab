use crate::fluid::fields::FluidBuffers;
use crate::fluid::pipelines::{buf_entry, make_compute, storage_entry, uniform_entry};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThermalClearKind {
    Temp,
    Fuel,
    BurnRate,
}

pub struct ThermalPipelines {
    pub apply_buoyancy: wgpu::ComputePipeline,
    pub temp_forward: wgpu::ComputePipeline,
    pub temp_backward: wgpu::ComputePipeline,
    pub temp_combine: wgpu::ComputePipeline,
    pub temp_diffuse: wgpu::ComputePipeline,
    pub clear_temp_channel: wgpu::ComputePipeline,
    pub clear_fuel_channel: wgpu::ComputePipeline,
    pub clear_burn_rate_channel: wgpu::ComputePipeline,
    /// Indexed by current `vel_swap` AFTER velocity advection swap:
    /// reads `u[vs], v[vs], temp[1-vs]` and writes `temp[vs]`.
    pub bgs: [wgpu::BindGroup; 2],
    /// [vel_swap][0 = temp_out->temp_hat, 1 = temp_hat->temp_out]
    pub diff_bgs: [[wgpu::BindGroup; 2]; 2],
}

impl ThermalPipelines {
    pub fn new(
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        params_buf: &wgpu::Buffer,
        bc_buf: &wgpu::Buffer,
    ) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("thermal-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, true),
                uniform_entry(8),
            ],
        });

        let thermal_src = crate::fluid::with_sym_sample(include_str!("shaders/thermal.wgsl"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("thermal-shader"),
            source: wgpu::ShaderSource::Wgsl(thermal_src.into()),
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("thermal-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let apply_buoyancy = make_compute(device, "apply-buoyancy", &pl, &module, "apply_buoyancy");
        let temp_forward =
            make_compute(device, "temp-forward", &pl, &module, "temp_advect_forward");
        let temp_backward = make_compute(
            device,
            "temp-backward",
            &pl,
            &module,
            "temp_advect_backward",
        );
        let temp_combine = make_compute(
            device,
            "temp-combine",
            &pl,
            &module,
            "temp_maccormack_combine",
        );

        let diff_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("thermal-diff-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(7, true),
                storage_entry(9, true),
                storage_entry(10, false),
            ],
        });
        let diff_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("thermal-diff-pl"),
            bind_group_layouts: &[Some(&diff_bgl)],
            immediate_size: 0,
        });
        let temp_diffuse = make_compute(device, "temp-diffuse", &diff_pl, &module, "temp_diffuse");
        let clear_temp_channel = make_compute(
            device,
            "clear-temp-channel",
            &pl,
            &module,
            "clear_temp_channel",
        );
        let clear_fuel_channel = make_compute(
            device,
            "clear-fuel-channel",
            &pl,
            &module,
            "clear_fuel_channel",
        );
        let clear_burn_rate_channel = make_compute(
            device,
            "clear-burn-rate-channel",
            &pl,
            &module,
            "clear_burn_rate_channel",
        );

        let u_pair = [&buffers.u.a, &buffers.u.b];
        let v_pair = [&buffers.v.a, &buffers.v.b];
        let temp_pair = [&buffers.temperature.a, &buffers.temperature.b];

        let bgs = std::array::from_fn(|vs| {
            let prev_t = 1 - vs;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("thermal-bg"),
                layout: &bgl,
                entries: &[
                    buf_entry(0, params_buf),
                    buf_entry(1, u_pair[vs]),
                    buf_entry(2, v_pair[vs]),
                    buf_entry(3, temp_pair[prev_t]),
                    buf_entry(4, &buffers.temp_hat),
                    buf_entry(5, &buffers.temp_back),
                    buf_entry(6, temp_pair[vs]),
                    buf_entry(7, &buffers.solid_fraction),
                    buf_entry(8, bc_buf),
                ],
            })
        });

        let diff_bgs = std::array::from_fn(|vs| {
            let dir0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("thermal-diff-a-bg"),
                layout: &diff_bgl,
                entries: &[
                    buf_entry(0, params_buf),
                    buf_entry(7, &buffers.solid_fraction),
                    buf_entry(9, temp_pair[vs]),
                    buf_entry(10, &buffers.temp_hat),
                ],
            });
            let dir1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("thermal-diff-b-bg"),
                layout: &diff_bgl,
                entries: &[
                    buf_entry(0, params_buf),
                    buf_entry(7, &buffers.solid_fraction),
                    buf_entry(9, &buffers.temp_hat),
                    buf_entry(10, temp_pair[vs]),
                ],
            });
            [dir0, dir1]
        });

        Self {
            apply_buoyancy,
            temp_forward,
            temp_backward,
            temp_combine,
            temp_diffuse,
            clear_temp_channel,
            clear_fuel_channel,
            clear_burn_rate_channel,
            bgs,
            diff_bgs,
        }
    }

    pub fn encode_clear_channel(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        vel_n: u32,
        vel_swap: usize,
        kind: ThermalClearKind,
    ) {
        let wg = vel_n.div_ceil(16);
        let (label, pipe) = match kind {
            ThermalClearKind::Temp => ("clear-temp-pass", &self.clear_temp_channel),
            ThermalClearKind::Fuel => ("clear-fuel-pass", &self.clear_fuel_channel),
            ThermalClearKind::BurnRate => ("clear-burn-rate-pass", &self.clear_burn_rate_channel),
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.bgs[vel_swap], &[]);
        pass.set_pipeline(pipe);
        pass.dispatch_workgroups(wg, wg, 1);
    }
}
