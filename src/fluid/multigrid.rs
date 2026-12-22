use bytemuck::{Pod, Zeroable};

use crate::fluid::fields::FluidBuffers;
use crate::fluid::pipelines::{
    buf_entry, make_bg, make_bgl, make_compute, make_pl, make_wgsl, storage_entry, uniform_entry,
};
use crate::gpu::buffers::create_zeroed_storage_buffer;

pub const DEFAULT_MG_VCYCLES: u32 = 4;
const PRE_SMOOTH_SWEEPS: u32 = 2;
const POST_SMOOTH_SWEEPS: u32 = 2;
const MIN_COARSE_N: u32 = 4;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MgLevelParams {
    n_fine: u32,
    n_coarse: u32,
    omega: f32,
    bc_packed: u32,
}

fn create_init_uniform(device: &wgpu::Device, label: &str, data: &MgLevelParams) -> wgpu::Buffer {
    let bytes = bytemuck::bytes_of(data);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    buf.slice(..)
        .get_mapped_range_mut()
        .expect("mapped_at_creation buffer range")
        .copy_from_slice(bytes);
    buf.unmap();
    buf
}

struct MgLevel {
    n: u32,
    omega: f32,
    smooth_params: wgpu::Buffer,
    pair_params: Option<(u32, wgpu::Buffer)>,
    smooth_bg: wgpu::BindGroup,
    residual_bg: Option<wgpu::BindGroup>,
    coarsen_faces_bg: Option<wgpu::BindGroup>,
    restrict_bg: Option<wgpu::BindGroup>,
    prolongate_bg: Option<wgpu::BindGroup>,
}

pub struct MultigridSolver {
    init_finest: wgpu::ComputePipeline,
    coarsen_faces: wgpu::ComputePipeline,
    smooth_red: wgpu::ComputePipeline,
    smooth_black: wgpu::ComputePipeline,
    solve_coarsest: wgpu::ComputePipeline,
    compute_residual: wgpu::ComputePipeline,
    restrict: wgpu::ComputePipeline,
    prolongate_add: wgpu::ComputePipeline,
    init_finest_bg: wgpu::BindGroup,
    levels: Vec<MgLevel>,
    last_bc_packed: u32,
    pub vcycles: u32,
}

impl MultigridSolver {
    pub fn new(device: &wgpu::Device, buffers: &FluidBuffers, params_buf: &wgpu::Buffer) -> Self {
        let vel_n = buffers.dims.vel_n;
        assert!(
            vel_n.is_power_of_two() && vel_n >= MIN_COARSE_N,
            "Multigrid requires power-of-two vel_n >= {MIN_COARSE_N}, got {vel_n}"
        );

        let shader = make_wgsl(
            device,
            "multigrid-shader",
            include_str!("shaders/multigrid.wgsl"),
        );

        let stage = |name: &str, entry: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            let bgl = make_bgl(device, name, entries);
            let pl = make_pl(device, name, &[Some(&bgl)]);
            let pipe = make_compute(device, name, &pl, &shader, entry);
            (bgl, pipe)
        };
        let (init_bgl, init_finest) = stage(
            "mg-init-finest",
            "mg_init_finest",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        );
        let (coarsen_bgl, coarsen_faces) = stage(
            "mg-coarsen-faces",
            "mg_coarsen_faces",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        );

        let smooth_bgl = make_bgl(
            device,
            "mg-smooth-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, true),
            ],
        );
        let smooth_pl = make_pl(device, "mg-smooth-pl", &[Some(&smooth_bgl)]);
        let smooth_red = make_compute(
            device,
            "mg-smooth-red",
            &smooth_pl,
            &shader,
            "mg_smooth_red",
        );
        let smooth_black = make_compute(
            device,
            "mg-smooth-black",
            &smooth_pl,
            &shader,
            "mg_smooth_black",
        );
        let solve_coarsest = make_compute(
            device,
            "mg-solve-coarsest",
            &smooth_pl,
            &shader,
            "mg_solve_coarsest",
        );

        let res_bgl = make_bgl(
            device,
            "mg-res-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        );
        let res_pl = make_pl(device, "mg-res-pl", &[Some(&res_bgl)]);
        let compute_residual = make_compute(
            device,
            "mg-compute-residual",
            &res_pl,
            &shader,
            "mg_compute_residual",
        );

        let restrict_bgl = make_bgl(
            device,
            "mg-restrict-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
            ],
        );
        let restrict_pl = make_pl(device, "mg-restrict-pl", &[Some(&restrict_bgl)]);
        let restrict = make_compute(device, "mg-restrict", &restrict_pl, &shader, "mg_restrict");

        let prol_bgl = make_bgl(
            device,
            "mg-prol-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
            ],
        );
        let prol_pl = make_pl(device, "mg-prol-pl", &[Some(&prol_bgl)]);
        let prolongate_add = make_compute(
            device,
            "mg-prolongate-add",
            &prol_pl,
            &shader,
            "mg_prolongate_add",
        );

        // Compute level sizes: vel_n, vel_n/2, ..., MIN_COARSE_N
        let mut sizes = Vec::new();
        let mut n = vel_n;
        loop {
            sizes.push(n);
            if n <= MIN_COARSE_N {
                break;
            }
            n /= 2;
        }
        let num_levels = sizes.len();

        // Allocate per-level storage buffers first so adjacent levels can cross-bind
        let f32_bytes = std::mem::size_of::<f32>() as u64;
        let vec2_bytes = std::mem::size_of::<[f32; 2]>() as u64;
        let empty = wgpu::BufferUsages::empty();

        let mut x_bufs: Vec<Option<wgpu::Buffer>> = Vec::with_capacity(num_levels);
        let mut rhs_bufs: Vec<wgpu::Buffer> = Vec::with_capacity(num_levels);
        let mut res_bufs: Vec<Option<wgpu::Buffer>> = Vec::with_capacity(num_levels);
        let mut faces_bufs: Vec<wgpu::Buffer> = Vec::with_capacity(num_levels);

        for (lvl_idx, &ln) in sizes.iter().enumerate() {
            let cells = u64::from(ln) * u64::from(ln);
            let x_buf = if lvl_idx == 0 {
                None // Level 0 operates directly on buffers.p
            } else {
                Some(create_zeroed_storage_buffer(
                    device,
                    "mg-x",
                    cells * f32_bytes,
                    empty,
                ))
            };
            let rhs_buf = create_zeroed_storage_buffer(device, "mg-rhs", cells * f32_bytes, empty);
            let res_buf = if lvl_idx + 1 < num_levels {
                Some(create_zeroed_storage_buffer(
                    device,
                    "mg-res",
                    cells * f32_bytes,
                    empty,
                ))
            } else {
                None
            };
            let faces_buf =
                create_zeroed_storage_buffer(device, "mg-faces", cells * vec2_bytes, empty);
            x_bufs.push(x_buf);
            rhs_bufs.push(rhs_buf);
            res_bufs.push(res_buf);
            faces_bufs.push(faces_buf);
        }

        let init_finest_bg = make_bg(
            device,
            "mg-init-finest-bg",
            &init_bgl,
            &[
                buf_entry(0, params_buf),
                buf_entry(1, &buffers.div),
                buf_entry(2, &buffers.solid_fraction),
                buf_entry(3, &rhs_bufs[0]),
                buf_entry(4, &faces_bufs[0]),
            ],
        );

        fn level_x<'a>(
            idx: usize,
            p0: &'a wgpu::Buffer,
            bufs: &'a [Option<wgpu::Buffer>],
        ) -> &'a wgpu::Buffer {
            if idx == 0 {
                p0
            } else {
                bufs[idx].as_ref().expect("coarse level has x buffer")
            }
        }

        let mut levels = Vec::with_capacity(num_levels);

        for (lvl_idx, &ln) in sizes.iter().enumerate() {
            let is_coarsest = lvl_idx + 1 == num_levels;
            let omega = if is_coarsest { 1.15 } else { 1.0 };
            let sp = create_init_uniform(
                device,
                "mg-smooth-params",
                &MgLevelParams {
                    n_fine: ln,
                    n_coarse: ln,
                    omega,
                    bc_packed: 0,
                },
            );
            let smooth_bg = make_bg(
                device,
                "mg-smooth-bg",
                &smooth_bgl,
                &[
                    buf_entry(0, &sp),
                    buf_entry(1, level_x(lvl_idx, &buffers.p, &x_bufs)),
                    buf_entry(2, &rhs_bufs[lvl_idx]),
                    buf_entry(3, &faces_bufs[lvl_idx]),
                ],
            );

            let (pair_params, residual_bg, coarsen_faces_bg, restrict_bg, prolongate_bg) =
                if !is_coarsest {
                    let cn = sizes[lvl_idx + 1];
                    let pp = create_init_uniform(
                        device,
                        "mg-pair-params",
                        &MgLevelParams {
                            n_fine: ln,
                            n_coarse: cn,
                            omega: 1.0,
                            bc_packed: 0,
                        },
                    );
                    let res_buf = res_bufs[lvl_idx].as_ref().expect("non-coarsest has res");
                    let residual_bg = make_bg(
                        device,
                        "mg-res-bg",
                        &res_bgl,
                        &[
                            buf_entry(0, &sp),
                            buf_entry(1, level_x(lvl_idx, &buffers.p, &x_bufs)),
                            buf_entry(2, &rhs_bufs[lvl_idx]),
                            buf_entry(3, &faces_bufs[lvl_idx]),
                            buf_entry(4, res_buf),
                        ],
                    );
                    let coarsen_bg = make_bg(
                        device,
                        "mg-coarsen-bg",
                        &coarsen_bgl,
                        &[
                            buf_entry(0, &pp),
                            buf_entry(1, &faces_bufs[lvl_idx]),
                            buf_entry(2, &faces_bufs[lvl_idx + 1]),
                        ],
                    );
                    let restrict_bg = make_bg(
                        device,
                        "mg-restrict-bg",
                        &restrict_bgl,
                        &[
                            buf_entry(0, &pp),
                            buf_entry(1, res_buf),
                            buf_entry(2, &rhs_bufs[lvl_idx + 1]),
                            buf_entry(3, level_x(lvl_idx + 1, &buffers.p, &x_bufs)),
                        ],
                    );
                    let prol_bg = make_bg(
                        device,
                        "mg-prol-bg",
                        &prol_bgl,
                        &[
                            buf_entry(0, &pp),
                            buf_entry(1, level_x(lvl_idx, &buffers.p, &x_bufs)),
                            buf_entry(2, level_x(lvl_idx + 1, &buffers.p, &x_bufs)),
                            buf_entry(3, &faces_bufs[lvl_idx]),
                            buf_entry(4, &faces_bufs[lvl_idx + 1]),
                        ],
                    );
                    (
                        Some((cn, pp)),
                        Some(residual_bg),
                        Some(coarsen_bg),
                        Some(restrict_bg),
                        Some(prol_bg),
                    )
                } else {
                    (None, None, None, None, None)
                };

            levels.push(MgLevel {
                n: ln,
                omega,
                smooth_params: sp,
                pair_params,
                smooth_bg,
                residual_bg,
                coarsen_faces_bg,
                restrict_bg,
                prolongate_bg,
            });
        }

        Self {
            init_finest,
            coarsen_faces,
            smooth_red,
            smooth_black,
            solve_coarsest,
            compute_residual,
            restrict,
            prolongate_add,
            init_finest_bg,
            levels,
            last_bc_packed: 0,
            vcycles: DEFAULT_MG_VCYCLES,
        }
    }

    pub fn sync_bc(&mut self, queue: &wgpu::Queue, bc_packed: u32) {
        if self.last_bc_packed == bc_packed {
            return;
        }
        self.last_bc_packed = bc_packed;
        for level in &self.levels {
            let data = MgLevelParams {
                n_fine: level.n,
                n_coarse: level.n,
                omega: level.omega,
                bc_packed,
            };
            queue.write_buffer(&level.smooth_params, 0, bytemuck::bytes_of(&data));
            if let Some((cn, pp_buf)) = &level.pair_params {
                let pdata = MgLevelParams {
                    n_fine: level.n,
                    n_coarse: *cn,
                    omega: 1.0,
                    bc_packed,
                };
                queue.write_buffer(pp_buf, 0, bytemuck::bytes_of(&pdata));
            }
        }
    }

    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    pub fn encode_solve<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>) {
        let num_levels = self.levels.len();
        let coarsest = num_levels - 1;

        // 1. Build finest rhs + face weights from current div & solid_fraction
        let wg0 = self.levels[0].n.div_ceil(8);
        pass.set_pipeline(&self.init_finest);
        pass.set_bind_group(0, &self.init_finest_bg, &[]);
        pass.dispatch_workgroups(wg0, wg0, 1);

        // 2. Coarsen face openness weights down the hierarchy
        pass.set_pipeline(&self.coarsen_faces);
        for l in 0..coarsest {
            let wgc = self.levels[l + 1].n.div_ceil(8);
            pass.set_bind_group(0, self.levels[l].coarsen_faces_bg.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(wgc, wgc, 1);
        }

        // 3. Execute V-cycles
        for _ in 0..self.vcycles {
            // Downward sweep: pre-smooth -> residual -> restrict
            for l in 0..coarsest {
                let wg = self.levels[l].n.div_ceil(8);
                pass.set_bind_group(0, &self.levels[l].smooth_bg, &[]);
                for _ in 0..PRE_SMOOTH_SWEEPS {
                    pass.set_pipeline(&self.smooth_red);
                    pass.dispatch_workgroups(wg, wg, 1);
                    pass.set_pipeline(&self.smooth_black);
                    pass.dispatch_workgroups(wg, wg, 1);
                }

                pass.set_pipeline(&self.compute_residual);
                pass.set_bind_group(0, self.levels[l].residual_bg.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(wg, wg, 1);

                let wgc = self.levels[l + 1].n.div_ceil(8);
                pass.set_pipeline(&self.restrict);
                pass.set_bind_group(0, self.levels[l].restrict_bg.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(wgc, wgc, 1);
            }

            // Coarsest level solve (4x4 grid, 24 RB-SOR sweeps in 1 shared-memory dispatch)
            pass.set_bind_group(0, &self.levels[coarsest].smooth_bg, &[]);
            pass.set_pipeline(&self.solve_coarsest);
            pass.dispatch_workgroups(1, 1, 1);

            // Upward sweep: prolongate & add -> post-smooth
            for l in (0..coarsest).rev() {
                let wg = self.levels[l].n.div_ceil(8);
                pass.set_pipeline(&self.prolongate_add);
                pass.set_bind_group(0, self.levels[l].prolongate_bg.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(wg, wg, 1);

                pass.set_bind_group(0, &self.levels[l].smooth_bg, &[]);
                for _ in 0..POST_SMOOTH_SWEEPS {
                    pass.set_pipeline(&self.smooth_red);
                    pass.dispatch_workgroups(wg, wg, 1);
                    pass.set_pipeline(&self.smooth_black);
                    pass.dispatch_workgroups(wg, wg, 1);
                }
            }
        }
    }
}
