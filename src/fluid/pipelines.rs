use crate::fluid::fields::FluidBuffers;

pub struct FluidPipelines {
    pub apply_vel_sources: wgpu::ComputePipeline,
    pub apply_tracer_sources: wgpu::ComputePipeline,
    pub apply_temp_sources: wgpu::ComputePipeline,
    pub advect_u_forward: wgpu::ComputePipeline,
    pub advect_v_forward: wgpu::ComputePipeline,
    pub advect_u_backward: wgpu::ComputePipeline,
    pub advect_v_backward: wgpu::ComputePipeline,
    pub advect_u_combine: wgpu::ComputePipeline,
    pub advect_v_combine: wgpu::ComputePipeline,
    pub enforce_boundaries: wgpu::ComputePipeline,
    pub compute_divergence: wgpu::ComputePipeline,
    pub subtract_gradient: wgpu::ComputePipeline,
    pub compute_vorticity: wgpu::ComputePipeline,
    pub apply_vorticity_u: wgpu::ComputePipeline,
    pub apply_vorticity_v: wgpu::ComputePipeline,
    pub subtract_mean_p: wgpu::ComputePipeline,
    pub rbgs_red: wgpu::ComputePipeline,
    pub rbgs_black: wgpu::ComputePipeline,
    pub dye_forward: wgpu::ComputePipeline,
    pub dye_backward: wgpu::ComputePipeline,
    pub dye_combine: wgpu::ComputePipeline,
    pub dye_single: wgpu::ComputePipeline,

    pub sources_bgs: [[wgpu::BindGroup; 2]; 2],
    pub advect_vel_bgs: [wgpu::BindGroup; 2],
    pub advect_vel_bwd_bgs: [wgpu::BindGroup; 2],
    pub project_bgs: [wgpu::BindGroup; 2],
    pub rbgs_bg: wgpu::BindGroup,
    pub dye_bgs: [[wgpu::BindGroup; 2]; 2],
    pub sources_f16: Option<SourcesF16>,
    pub dye_f16: Option<DyeF16>,
}

pub struct SourcesF16 {
    pub apply_vel_sources: wgpu::ComputePipeline,
    pub apply_tracer_sources: wgpu::ComputePipeline,
    pub apply_temp_sources: wgpu::ComputePipeline,
    pub bgs: [[wgpu::BindGroup; 2]; 2],
}

pub struct DyeF16 {
    pub dye_forward: wgpu::ComputePipeline,
    pub dye_backward: wgpu::ComputePipeline,
    pub dye_combine: wgpu::ComputePipeline,
    pub dye_single: wgpu::ComputePipeline,
    pub bgs: [[wgpu::BindGroup; 2]; 2],
}

pub(crate) fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn make_compute(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

pub(crate) fn buf_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

pub(crate) fn make_bgl(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

pub(crate) fn make_pl(
    device: &wgpu::Device,
    label: &str,
    bgls: &[Option<&wgpu::BindGroupLayout>],
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: bgls,
        immediate_size: 0,
    })
}

pub(crate) fn make_wgsl(device: &wgpu::Device, label: &str, src: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    })
}

pub(crate) fn make_bg(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    entries: &[wgpu::BindGroupEntry<'_>],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries,
    })
}

impl FluidPipelines {
    pub fn new(
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        params_buf: &wgpu::Buffer,
        source_buf: &wgpu::Buffer,
        bc_buf: &wgpu::Buffer,
    ) -> Self {
        let u_pair = [&buffers.u.a, &buffers.u.b];
        let v_pair = [&buffers.v.a, &buffers.v.b];
        let t_pair = [&buffers.tracer.a, &buffers.tracer.b];
        let temp_pair = [&buffers.temperature.a, &buffers.temperature.b];
        let solid = &buffers.solid_fraction;

        // 1. Sources
        let sources_bgl = make_bgl(
            device,
            "sources-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                uniform_entry(5),
            ],
        );
        let sources_mod = make_wgsl(
            device,
            "sources-shader",
            &crate::fluid::tracer_f16::sources_shader(false),
        );
        let sources_pl = make_pl(device, "sources-pl", &[Some(&sources_bgl)]);
        let apply_vel_sources = make_compute(
            device,
            "apply-vel-sources",
            &sources_pl,
            &sources_mod,
            "apply_vel_sources",
        );
        let apply_tracer_sources = make_compute(
            device,
            "apply-tracer-sources",
            &sources_pl,
            &sources_mod,
            "apply_tracer_sources",
        );
        let apply_temp_sources = make_compute(
            device,
            "apply-temp-sources",
            &sources_pl,
            &sources_mod,
            "apply_temp_sources",
        );
        let sources_bgs = std::array::from_fn(|vs| {
            std::array::from_fn(|ts| {
                make_bg(
                    device,
                    "sources-bg",
                    &sources_bgl,
                    &[
                        buf_entry(0, source_buf),
                        buf_entry(1, u_pair[vs]),
                        buf_entry(2, v_pair[vs]),
                        buf_entry(3, t_pair[ts]),
                        buf_entry(4, temp_pair[vs]),
                        buf_entry(5, params_buf),
                    ],
                )
            })
        });

        // 2. Advect velocity (symmetric 2nd-order MacCormack with explicit read/read_write barrier transitions)
        let advect_bgl = make_bgl(
            device,
            "advect-vel-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, true),
                uniform_entry(8),
            ],
        );
        let advect_bwd_bgl = make_bgl(
            device,
            "advect-vel-bwd-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, true),
                uniform_entry(8),
            ],
        );
        let advect_src =
            crate::fluid::with_sym_sample(include_str!("shaders/advect_velocity.wgsl"));
        let advect_mod = make_wgsl(device, "advect-vel-shader", &advect_src);
        let advect_pl = make_pl(device, "advect-vel-pl", &[Some(&advect_bgl)]);
        let advect_bwd_src =
            crate::fluid::with_sym_sample(include_str!("shaders/advect_velocity_bwd.wgsl"));
        let advect_bwd_mod = make_wgsl(device, "advect-vel-bwd-shader", &advect_bwd_src);
        let advect_bwd_pl = make_pl(device, "advect-vel-bwd-pl", &[Some(&advect_bwd_bgl)]);

        let advect_u_forward = make_compute(
            device,
            "advect-u-fwd",
            &advect_pl,
            &advect_mod,
            "advect_u_forward",
        );
        let advect_v_forward = make_compute(
            device,
            "advect-v-fwd",
            &advect_pl,
            &advect_mod,
            "advect_v_forward",
        );
        let advect_u_backward = make_compute(
            device,
            "advect-u-bwd",
            &advect_bwd_pl,
            &advect_bwd_mod,
            "advect_u_backward",
        );
        let advect_v_backward = make_compute(
            device,
            "advect-v-bwd",
            &advect_bwd_pl,
            &advect_bwd_mod,
            "advect_v_backward",
        );
        let advect_u_combine = make_compute(
            device,
            "advect-u-combine",
            &advect_pl,
            &advect_mod,
            "maccormack_combine_u",
        );
        let advect_v_combine = make_compute(
            device,
            "advect-v-combine",
            &advect_pl,
            &advect_mod,
            "maccormack_combine_v",
        );
        let advect_vel_bgs = std::array::from_fn(|vs| {
            let dst = 1 - vs;
            make_bg(
                device,
                "advect-vel-bg",
                &advect_bgl,
                &[
                    buf_entry(0, params_buf),
                    buf_entry(1, u_pair[vs]),
                    buf_entry(2, v_pair[vs]),
                    buf_entry(3, u_pair[dst]),
                    buf_entry(4, v_pair[dst]),
                    buf_entry(5, &buffers.u_back),
                    buf_entry(6, &buffers.v_back),
                    buf_entry(7, solid),
                    buf_entry(8, bc_buf),
                ],
            )
        });
        let advect_vel_bwd_bgs = std::array::from_fn(|vs| {
            let dst = 1 - vs;
            make_bg(
                device,
                "advect-vel-bwd-bg",
                &advect_bwd_bgl,
                &[
                    buf_entry(0, params_buf),
                    buf_entry(1, u_pair[vs]),
                    buf_entry(2, v_pair[vs]),
                    buf_entry(3, u_pair[dst]),
                    buf_entry(4, v_pair[dst]),
                    buf_entry(5, &buffers.u_back),
                    buf_entry(6, &buffers.v_back),
                    buf_entry(7, solid),
                    buf_entry(8, bc_buf),
                ],
            )
        });

        // 3. Projection & vorticity
        let project_bgl = make_bgl(
            device,
            "project-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, true),
                storage_entry(7, true),
                uniform_entry(8),
                storage_entry(9, true),
            ],
        );
        let project_mod = make_wgsl(
            device,
            "project-shader",
            include_str!("shaders/project.wgsl"),
        );
        let project_pl = make_pl(device, "project-pl", &[Some(&project_bgl)]);
        let enforce_boundaries = make_compute(
            device,
            "enforce-boundaries",
            &project_pl,
            &project_mod,
            "enforce_boundaries",
        );
        let compute_divergence = make_compute(
            device,
            "compute-divergence",
            &project_pl,
            &project_mod,
            "compute_divergence",
        );
        let subtract_gradient = make_compute(
            device,
            "subtract-gradient",
            &project_pl,
            &project_mod,
            "subtract_gradient",
        );
        let compute_vorticity = make_compute(
            device,
            "compute-vorticity",
            &project_pl,
            &project_mod,
            "compute_vorticity",
        );
        let apply_vorticity_u = make_compute(
            device,
            "apply-vorticity-u",
            &project_pl,
            &project_mod,
            "apply_vorticity_u",
        );
        let apply_vorticity_v = make_compute(
            device,
            "apply-vorticity-v",
            &project_pl,
            &project_mod,
            "apply_vorticity_v",
        );
        let subtract_mean_p = make_compute(
            device,
            "subtract-mean-p",
            &project_pl,
            &project_mod,
            "subtract_mean_p",
        );
        let project_bgs = std::array::from_fn(|vs| {
            make_bg(
                device,
                "project-bg",
                &project_bgl,
                &[
                    buf_entry(0, params_buf),
                    buf_entry(1, u_pair[vs]),
                    buf_entry(2, v_pair[vs]),
                    buf_entry(3, &buffers.p),
                    buf_entry(4, &buffers.div),
                    buf_entry(5, &buffers.omega),
                    buf_entry(6, &buffers.stats),
                    buf_entry(7, solid),
                    buf_entry(8, bc_buf),
                    buf_entry(9, temp_pair[1 - vs]),
                ],
            )
        });

        // 4. Pressure RB-SOR
        let rbgs_bgl = make_bgl(
            device,
            "rbgs-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, true),
                uniform_entry(4),
            ],
        );
        let rbgs_mod = make_wgsl(
            device,
            "rbgs-shader",
            include_str!("shaders/pressure_rbgs.wgsl"),
        );
        let rbgs_pl = make_pl(device, "rbgs-pl", &[Some(&rbgs_bgl)]);
        let rbgs_red = make_compute(device, "rbgs-red", &rbgs_pl, &rbgs_mod, "rbgs_red");
        let rbgs_black = make_compute(device, "rbgs-black", &rbgs_pl, &rbgs_mod, "rbgs_black");
        let rbgs_bg = make_bg(
            device,
            "rbgs-bg",
            &rbgs_bgl,
            &[
                buf_entry(0, params_buf),
                buf_entry(1, &buffers.p),
                buf_entry(2, &buffers.div),
                buf_entry(3, solid),
                buf_entry(4, bc_buf),
            ],
        );

        // 5. Tracer MacCormack / BFECC
        let dye_bgl = make_bgl(
            device,
            "dye-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, true),
                uniform_entry(8),
                storage_entry(9, true),
            ],
        );
        let dye_src = crate::fluid::with_sym_sample(&crate::fluid::tracer_f16::dye_shader(false));
        let dye_mod = make_wgsl(device, "dye-shader", &dye_src);
        let dye_pl = make_pl(device, "dye-pl", &[Some(&dye_bgl)]);
        let dye_forward = make_compute(device, "dye-fwd", &dye_pl, &dye_mod, "advect_forward");
        let dye_backward = make_compute(device, "dye-bwd", &dye_pl, &dye_mod, "advect_backward");
        let dye_combine = make_compute(
            device,
            "dye-combine",
            &dye_pl,
            &dye_mod,
            "maccormack_combine",
        );
        let dye_single = make_compute(
            device,
            "dye-single",
            &dye_pl,
            &dye_mod,
            "advect_single_pass",
        );
        let dye_bgs = std::array::from_fn(|vs| {
            std::array::from_fn(|ts| {
                let dst = 1 - ts;
                make_bg(
                    device,
                    "dye-bg",
                    &dye_bgl,
                    &[
                        buf_entry(0, params_buf),
                        buf_entry(1, u_pair[vs]),
                        buf_entry(2, v_pair[vs]),
                        buf_entry(3, t_pair[ts]),
                        buf_entry(4, &buffers.tracer_hat),
                        buf_entry(5, &buffers.tracer_back),
                        buf_entry(6, t_pair[dst]),
                        buf_entry(7, solid),
                        buf_entry(8, bc_buf),
                        buf_entry(9, temp_pair[vs]),
                    ],
                )
            })
        });

        let supports_f16 = device.features().contains(wgpu::Features::SHADER_F16);
        let t16_pair = [&buffers.tracer_f16.a, &buffers.tracer_f16.b];
        let sources_f16 = if supports_f16 {
            let module = make_wgsl(
                device,
                "sources-f16-shader",
                &crate::fluid::tracer_f16::sources_shader(true),
            );
            let apply_vel_sources = make_compute(
                device,
                "apply-vel-sources-f16",
                &sources_pl,
                &module,
                "apply_vel_sources",
            );
            let apply_tracer_sources = make_compute(
                device,
                "apply-tracer-sources-f16",
                &sources_pl,
                &module,
                "apply_tracer_sources",
            );
            let apply_temp_sources = make_compute(
                device,
                "apply-temp-sources-f16",
                &sources_pl,
                &module,
                "apply_temp_sources",
            );
            let bgs = std::array::from_fn(|vs| {
                std::array::from_fn(|ts| {
                    make_bg(
                        device,
                        "sources-f16-bg",
                        &sources_bgl,
                        &[
                            buf_entry(0, source_buf),
                            buf_entry(1, u_pair[vs]),
                            buf_entry(2, v_pair[vs]),
                            buf_entry(3, t16_pair[ts]),
                            buf_entry(4, temp_pair[vs]),
                            buf_entry(5, params_buf),
                        ],
                    )
                })
            });
            Some(SourcesF16 {
                apply_vel_sources,
                apply_tracer_sources,
                apply_temp_sources,
                bgs,
            })
        } else {
            None
        };
        let dye_f16 = if supports_f16 {
            let src = crate::fluid::with_sym_sample(&crate::fluid::tracer_f16::dye_shader(true));
            let module = make_wgsl(device, "dye-f16-shader", &src);
            let dye_forward =
                make_compute(device, "dye-fwd-f16", &dye_pl, &module, "advect_forward");
            let dye_backward =
                make_compute(device, "dye-bwd-f16", &dye_pl, &module, "advect_backward");
            let dye_combine = make_compute(
                device,
                "dye-combine-f16",
                &dye_pl,
                &module,
                "maccormack_combine",
            );
            let dye_single = make_compute(
                device,
                "dye-single-f16",
                &dye_pl,
                &module,
                "advect_single_pass",
            );
            let bgs = std::array::from_fn(|vs| {
                std::array::from_fn(|ts| {
                    let dst = 1 - ts;
                    make_bg(
                        device,
                        "dye-f16-bg",
                        &dye_bgl,
                        &[
                            buf_entry(0, params_buf),
                            buf_entry(1, u_pair[vs]),
                            buf_entry(2, v_pair[vs]),
                            buf_entry(3, t16_pair[ts]),
                            buf_entry(4, &buffers.tracer_f16_hat),
                            buf_entry(5, &buffers.tracer_f16_back),
                            buf_entry(6, t16_pair[dst]),
                            buf_entry(7, solid),
                            buf_entry(8, bc_buf),
                            buf_entry(9, temp_pair[vs]),
                        ],
                    )
                })
            });
            Some(DyeF16 {
                dye_forward,
                dye_backward,
                dye_combine,
                dye_single,
                bgs,
            })
        } else {
            None
        };

        Self {
            apply_vel_sources,
            apply_tracer_sources,
            apply_temp_sources,
            advect_u_forward,
            advect_v_forward,
            advect_u_backward,
            advect_v_backward,
            advect_u_combine,
            advect_v_combine,
            enforce_boundaries,
            compute_divergence,
            subtract_gradient,
            compute_vorticity,
            apply_vorticity_u,
            apply_vorticity_v,
            subtract_mean_p,
            rbgs_red,
            rbgs_black,
            dye_forward,
            dye_backward,
            dye_combine,
            dye_single,
            sources_bgs,
            advect_vel_bgs,
            advect_vel_bwd_bgs,
            project_bgs,
            rbgs_bg,
            dye_bgs,
            sources_f16,
            dye_f16,
        }
    }
}
