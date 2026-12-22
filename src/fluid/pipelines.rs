use crate::fluid::fields::FluidBuffers;

pub struct FluidPipelines {
    pub apply_vel_sources: wgpu::ComputePipeline,
    pub apply_tracer_sources: wgpu::ComputePipeline,
    pub apply_temp_sources: wgpu::ComputePipeline,
    pub advect_u: wgpu::ComputePipeline,
    pub advect_v: wgpu::ComputePipeline,
    pub enforce_boundaries: wgpu::ComputePipeline,
    pub compute_divergence: wgpu::ComputePipeline,
    pub subtract_gradient: wgpu::ComputePipeline,
    pub compute_vorticity: wgpu::ComputePipeline,
    pub apply_vorticity_faces: wgpu::ComputePipeline,
    pub subtract_mean_p: wgpu::ComputePipeline,
    pub rbgs_red: wgpu::ComputePipeline,
    pub rbgs_black: wgpu::ComputePipeline,
    pub dye_forward: wgpu::ComputePipeline,
    pub dye_backward: wgpu::ComputePipeline,
    pub dye_combine: wgpu::ComputePipeline,
    pub reduce_vel: wgpu::ComputePipeline,
    pub reduce_tracer: wgpu::ComputePipeline,
    pub reduce_finalize: wgpu::ComputePipeline,

    pub sources_bgs: [[wgpu::BindGroup; 2]; 2],
    pub advect_vel_bgs: [wgpu::BindGroup; 2],
    pub project_bgs: [wgpu::BindGroup; 2],
    pub rbgs_bg: wgpu::BindGroup,
    pub dye_bgs: [[wgpu::BindGroup; 2]; 2],
    pub reduce_params_bg: wgpu::BindGroup,
    pub reduce_vel_bgs: [wgpu::BindGroup; 2],
    pub reduce_tracer_bgs: [wgpu::BindGroup; 2],
    pub reduce_finalize_bg: wgpu::BindGroup,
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

impl FluidPipelines {
    pub fn new(
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        params_buf: &wgpu::Buffer,
        source_buf: &wgpu::Buffer,
    ) -> Self {
        // 1. Sources
        let sources_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sources-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        });
        let sources_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sources-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sources.wgsl").into()),
        });
        let sources_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sources-pl"),
            bind_group_layouts: &[Some(&sources_bgl)],
            immediate_size: 0,
        });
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

        let u_pair = [&buffers.u.a, &buffers.u.b];
        let v_pair = [&buffers.v.a, &buffers.v.b];
        let t_pair = [&buffers.tracer.a, &buffers.tracer.b];
        let temp_pair = [&buffers.temperature.a, &buffers.temperature.b];

        let sources_bgs = std::array::from_fn(|vs| {
            std::array::from_fn(|ts| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sources-bg"),
                    layout: &sources_bgl,
                    entries: &[
                        buf_entry(0, source_buf),
                        buf_entry(1, u_pair[vs]),
                        buf_entry(2, v_pair[vs]),
                        buf_entry(3, t_pair[ts]),
                        buf_entry(4, temp_pair[vs]),
                    ],
                })
            })
        });

        // 2. Advect velocity
        let advect_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("advect-vel-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        });
        let advect_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("advect-vel-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/advect_velocity.wgsl").into()),
        });
        let advect_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("advect-vel-pl"),
            bind_group_layouts: &[Some(&advect_bgl)],
            immediate_size: 0,
        });
        let advect_u = make_compute(device, "advect-u", &advect_pl, &advect_mod, "advect_u");
        let advect_v = make_compute(device, "advect-v", &advect_pl, &advect_mod, "advect_v");
        let advect_vel_bgs = std::array::from_fn(|vs| {
            let dst = 1 - vs;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("advect-vel-bg"),
                layout: &advect_bgl,
                entries: &[
                    buf_entry(0, params_buf),
                    buf_entry(1, u_pair[vs]),
                    buf_entry(2, v_pair[vs]),
                    buf_entry(3, u_pair[dst]),
                    buf_entry(4, v_pair[dst]),
                ],
            })
        });

        // 3. Projection & vorticity
        let project_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("project-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, true),
            ],
        });
        let project_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("project-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/project.wgsl").into()),
        });
        let project_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("project-pl"),
            bind_group_layouts: &[Some(&project_bgl)],
            immediate_size: 0,
        });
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
        let apply_vorticity_faces = make_compute(
            device,
            "apply-vorticity-faces",
            &project_pl,
            &project_mod,
            "apply_vorticity_faces",
        );
        let subtract_mean_p = make_compute(
            device,
            "subtract-mean-p",
            &project_pl,
            &project_mod,
            "subtract_mean_p",
        );
        let project_bgs = std::array::from_fn(|vs| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("project-bg"),
                layout: &project_bgl,
                entries: &[
                    buf_entry(0, params_buf),
                    buf_entry(1, u_pair[vs]),
                    buf_entry(2, v_pair[vs]),
                    buf_entry(3, &buffers.p),
                    buf_entry(4, &buffers.div),
                    buf_entry(5, &buffers.omega),
                    buf_entry(6, &buffers.stats),
                ],
            })
        });

        // 4. Pressure RBGS
        let rbgs_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rbgs-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, true),
            ],
        });
        let rbgs_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rbgs-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/pressure_rbgs.wgsl").into()),
        });
        let rbgs_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rbgs-pl"),
            bind_group_layouts: &[Some(&rbgs_bgl)],
            immediate_size: 0,
        });
        let rbgs_red = make_compute(device, "rbgs-red", &rbgs_pl, &rbgs_mod, "rbgs_red");
        let rbgs_black = make_compute(device, "rbgs-black", &rbgs_pl, &rbgs_mod, "rbgs_black");
        let rbgs_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rbgs-bg"),
            layout: &rbgs_bgl,
            entries: &[
                buf_entry(0, params_buf),
                buf_entry(1, &buffers.p),
                buf_entry(2, &buffers.div),
            ],
        });

        // 5. Tracer MacCormack / BFECC
        let dye_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dye-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
            ],
        });
        let dye_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dye-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/dye_bfecc.wgsl").into()),
        });
        let dye_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dye-pl"),
            bind_group_layouts: &[Some(&dye_bgl)],
            immediate_size: 0,
        });
        let dye_forward = make_compute(device, "dye-fwd", &dye_pl, &dye_mod, "advect_forward");
        let dye_backward = make_compute(device, "dye-bwd", &dye_pl, &dye_mod, "advect_backward");
        let dye_combine = make_compute(
            device,
            "dye-combine",
            &dye_pl,
            &dye_mod,
            "maccormack_combine",
        );
        let dye_bgs = std::array::from_fn(|vs| {
            std::array::from_fn(|ts| {
                let dst = 1 - ts;
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("dye-bg"),
                    layout: &dye_bgl,
                    entries: &[
                        buf_entry(0, params_buf),
                        buf_entry(1, u_pair[vs]),
                        buf_entry(2, v_pair[vs]),
                        buf_entry(3, t_pair[ts]),
                        buf_entry(4, &buffers.tracer_hat),
                        buf_entry(5, &buffers.tracer_back),
                        buf_entry(6, t_pair[dst]),
                    ],
                })
            })
        });

        // 6. GPU parallel reduction (split groups so each stage stays <= 6 storage buffers)
        let reduce_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("reduce-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/reduce.wgsl").into()),
        });
        let reduce_params_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("reduce-params-bgl"),
            entries: &[uniform_entry(0)],
        });
        let reduce_vel_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("reduce-vel-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
            ],
        });
        let reduce_tracer_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("reduce-tracer-bgl"),
            entries: &[storage_entry(0, true), storage_entry(1, false)],
        });
        let reduce_finalize_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("reduce-finalize-bgl"),
                entries: &[
                    storage_entry(0, true),
                    storage_entry(1, true),
                    storage_entry(2, false),
                ],
            });

        let reduce_vel_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("reduce-vel-pl"),
            bind_group_layouts: &[Some(&reduce_vel_bgl)],
            immediate_size: 0,
        });
        let reduce_tracer_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("reduce-tracer-pl"),
            bind_group_layouts: &[Some(&reduce_params_bgl), Some(&reduce_tracer_bgl)],
            immediate_size: 0,
        });
        let reduce_finalize_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("reduce-finalize-pl"),
            bind_group_layouts: &[Some(&reduce_params_bgl), None, Some(&reduce_finalize_bgl)],
            immediate_size: 0,
        });

        let reduce_vel = make_compute(
            device,
            "reduce-vel",
            &reduce_vel_pl,
            &reduce_mod,
            "reduce_vel_pass1",
        );
        let reduce_tracer = make_compute(
            device,
            "reduce-tracer",
            &reduce_tracer_pl,
            &reduce_mod,
            "reduce_tracer_pass1",
        );
        let reduce_finalize = make_compute(
            device,
            "reduce-finalize",
            &reduce_finalize_pl,
            &reduce_mod,
            "reduce_finalize",
        );

        let reduce_params_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("reduce-params-bg"),
            layout: &reduce_params_bgl,
            entries: &[buf_entry(0, params_buf)],
        });
        let reduce_vel_bgs = std::array::from_fn(|vs| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("reduce-vel-bg"),
                layout: &reduce_vel_bgl,
                entries: &[
                    buf_entry(0, params_buf),
                    buf_entry(1, u_pair[vs]),
                    buf_entry(2, v_pair[vs]),
                    buf_entry(3, &buffers.p),
                    buf_entry(4, &buffers.omega),
                    buf_entry(5, temp_pair[vs]),
                    buf_entry(6, &buffers.vel_partials),
                ],
            })
        });
        let reduce_tracer_bgs = std::array::from_fn(|ts| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("reduce-tracer-bg"),
                layout: &reduce_tracer_bgl,
                entries: &[
                    buf_entry(0, t_pair[ts]),
                    buf_entry(1, &buffers.tracer_partials),
                ],
            })
        });
        let reduce_finalize_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("reduce-finalize-bg"),
            layout: &reduce_finalize_bgl,
            entries: &[
                buf_entry(0, &buffers.vel_partials),
                buf_entry(1, &buffers.tracer_partials),
                buf_entry(2, &buffers.stats),
            ],
        });

        Self {
            apply_vel_sources,
            apply_tracer_sources,
            apply_temp_sources,
            advect_u,
            advect_v,
            enforce_boundaries,
            compute_divergence,
            subtract_gradient,
            compute_vorticity,
            apply_vorticity_faces,
            subtract_mean_p,
            rbgs_red,
            rbgs_black,
            dye_forward,
            dye_backward,
            dye_combine,
            reduce_vel,
            reduce_tracer,
            reduce_finalize,
            sources_bgs,
            advect_vel_bgs,
            project_bgs,
            rbgs_bg,
            dye_bgs,
            reduce_params_bg,
            reduce_vel_bgs,
            reduce_tracer_bgs,
            reduce_finalize_bg,
        }
    }
}
