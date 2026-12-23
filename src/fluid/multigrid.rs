use bytemuck::{Pod, Zeroable};

use crate::fluid::fields::FluidBuffers;
use crate::fluid::pipelines::{
    buf_entry, make_bg, make_bgl, make_compute, make_pl, make_wgsl, storage_entry, uniform_entry,
};
use crate::gpu::buffers::create_zeroed_storage_buffer;

pub const DEFAULT_MG_VCYCLES: u32 = 4;
const PRE_SMOOTH_PAIRS: u32 = 2; // 2 ping-pong pairs = 4 symmetric Weighted-Jacobi sweeps
const POST_SMOOTH_PAIRS: u32 = 2;
const JACOBI_OMEGA: f32 = 0.8; // Optimal 2D Poisson smoother weight (4/5)
const MIN_COARSE_N: u32 = 16;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MgLevelParams {
    n_fine: u32,
    n_coarse: u32,
    omega: f32,
    _pad: u32,
}

fn create_init_uniform(device: &wgpu::Device, label: &str, data: &MgLevelParams) -> wgpu::Buffer {
    let bytes = bytemuck::bytes_of(data);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM,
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
    smooth_fwd_bg: Option<wgpu::BindGroup>,
    smooth_bwd_bg: Option<wgpu::BindGroup>,
    coarsest_bg: Option<wgpu::BindGroup>,
    residual_bg: Option<wgpu::BindGroup>,
    coarsen_faces_bg: Option<wgpu::BindGroup>,
    restrict_bg: Option<wgpu::BindGroup>,
    prolongate_bg: Option<wgpu::BindGroup>,
}

pub struct MultigridSolver {
    init_finest: wgpu::ComputePipeline,
    coarsen_faces: wgpu::ComputePipeline,
    smooth_jacobi: wgpu::ComputePipeline,
    solve_coarsest: wgpu::ComputePipeline,
    compute_residual: wgpu::ComputePipeline,
    restrict: wgpu::ComputePipeline,
    prolongate_add: wgpu::ComputePipeline,
    init_finest_bg: wgpu::BindGroup,
    levels: Vec<MgLevel>,
    pub vcycles: u32,
}

impl MultigridSolver {
    pub fn new(
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        params_buf: &wgpu::Buffer,
        bc_buf: &wgpu::Buffer,
    ) -> Self {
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

        let (smooth_bgl, smooth_jacobi) = stage(
            "mg-smooth-jacobi",
            "mg_smooth_jacobi",
            &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, true),
                uniform_entry(5),
            ],
        );
        let (coarsest_bgl, solve_coarsest) = stage(
            "mg-solve-coarsest",
            "mg_solve_coarsest",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, true),
                uniform_entry(4),
            ],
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
                uniform_entry(5),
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
                uniform_entry(5),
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
            let sp = create_init_uniform(
                device,
                "mg-smooth-params",
                &MgLevelParams {
                    n_fine: ln,
                    n_coarse: ln,
                    omega: JACOBI_OMEGA,
                    _pad: 0,
                },
            );
            let x_cur = level_x(lvl_idx, &buffers.p, &x_bufs);

            if !is_coarsest {
                let cn = sizes[lvl_idx + 1];
                let pp = create_init_uniform(
                    device,
                    "mg-pair-params",
                    &MgLevelParams {
                        n_fine: ln,
                        n_coarse: cn,
                        omega: 1.0,
                        _pad: 0,
                    },
                );
                let res_buf = res_bufs[lvl_idx].as_ref().expect("non-coarsest has res");
                // Reuse idle res_buf as ping-pong scratch during Weighted-Jacobi smoothing.
                let smooth_fwd_bg = make_bg(
                    device,
                    "mg-smooth-fwd-bg",
                    &smooth_bgl,
                    &[
                        buf_entry(0, &sp),
                        buf_entry(1, x_cur),
                        buf_entry(2, res_buf),
                        buf_entry(3, &rhs_bufs[lvl_idx]),
                        buf_entry(4, &faces_bufs[lvl_idx]),
                        buf_entry(5, bc_buf),
                    ],
                );
                let smooth_bwd_bg = make_bg(
                    device,
                    "mg-smooth-bwd-bg",
                    &smooth_bgl,
                    &[
                        buf_entry(0, &sp),
                        buf_entry(1, res_buf),
                        buf_entry(2, x_cur),
                        buf_entry(3, &rhs_bufs[lvl_idx]),
                        buf_entry(4, &faces_bufs[lvl_idx]),
                        buf_entry(5, bc_buf),
                    ],
                );
                let residual_bg = make_bg(
                    device,
                    "mg-res-bg",
                    &res_bgl,
                    &[
                        buf_entry(0, &sp),
                        buf_entry(1, x_cur),
                        buf_entry(2, &rhs_bufs[lvl_idx]),
                        buf_entry(3, &faces_bufs[lvl_idx]),
                        buf_entry(4, res_buf),
                        buf_entry(5, bc_buf),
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
                        buf_entry(1, x_cur),
                        buf_entry(2, level_x(lvl_idx + 1, &buffers.p, &x_bufs)),
                        buf_entry(3, &faces_bufs[lvl_idx]),
                        buf_entry(4, &faces_bufs[lvl_idx + 1]),
                        buf_entry(5, bc_buf),
                    ],
                );
                levels.push(MgLevel {
                    n: ln,
                    smooth_fwd_bg: Some(smooth_fwd_bg),
                    smooth_bwd_bg: Some(smooth_bwd_bg),
                    coarsest_bg: None,
                    residual_bg: Some(residual_bg),
                    coarsen_faces_bg: Some(coarsen_bg),
                    restrict_bg: Some(restrict_bg),
                    prolongate_bg: Some(prol_bg),
                });
            } else {
                let coarsest_bg = make_bg(
                    device,
                    "mg-coarsest-bg",
                    &coarsest_bgl,
                    &[
                        buf_entry(0, &sp),
                        buf_entry(1, x_cur),
                        buf_entry(2, &rhs_bufs[lvl_idx]),
                        buf_entry(3, &faces_bufs[lvl_idx]),
                        buf_entry(4, bc_buf),
                    ],
                );
                levels.push(MgLevel {
                    n: ln,
                    smooth_fwd_bg: None,
                    smooth_bwd_bg: None,
                    coarsest_bg: Some(coarsest_bg),
                    residual_bg: None,
                    coarsen_faces_bg: None,
                    restrict_bg: None,
                    prolongate_bg: None,
                });
            }
        }

        Self {
            init_finest,
            coarsen_faces,
            smooth_jacobi,
            solve_coarsest,
            compute_residual,
            restrict,
            prolongate_add,
            init_finest_bg,
            levels,
            vcycles: DEFAULT_MG_VCYCLES,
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

        // 3. Execute symmetric Weighted-Jacobi V-cycles
        for _ in 0..self.vcycles {
            // Downward sweep: pre-smooth -> residual -> restrict
            for l in 0..coarsest {
                let wg = self.levels[l].n.div_ceil(8);
                let fwd = self.levels[l].smooth_fwd_bg.as_ref().unwrap();
                let bwd = self.levels[l].smooth_bwd_bg.as_ref().unwrap();
                pass.set_pipeline(&self.smooth_jacobi);
                let pre_pairs = PRE_SMOOTH_PAIRS;
                for _ in 0..pre_pairs {
                    pass.set_bind_group(0, fwd, &[]);
                    pass.dispatch_workgroups(wg, wg, 1);
                    pass.set_bind_group(0, bwd, &[]);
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

            // Coarsest level solve (4x4 grid, 48 symmetric Weighted-Jacobi sweeps in shared memory)
            pass.set_bind_group(0, self.levels[coarsest].coarsest_bg.as_ref().unwrap(), &[]);
            pass.set_pipeline(&self.solve_coarsest);
            pass.dispatch_workgroups(1, 1, 1);

            // Upward sweep: prolongate & add -> post-smooth
            for l in (0..coarsest).rev() {
                let wg = self.levels[l].n.div_ceil(8);
                pass.set_pipeline(&self.prolongate_add);
                pass.set_bind_group(0, self.levels[l].prolongate_bg.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(wg, wg, 1);

                let fwd = self.levels[l].smooth_fwd_bg.as_ref().unwrap();
                let bwd = self.levels[l].smooth_bwd_bg.as_ref().unwrap();
                pass.set_pipeline(&self.smooth_jacobi);
                let post_pairs = POST_SMOOTH_PAIRS;
                for _ in 0..post_pairs {
                    pass.set_bind_group(0, fwd, &[]);
                    pass.dispatch_workgroups(wg, wg, 1);
                    pass.set_bind_group(0, bwd, &[]);
                    pass.dispatch_workgroups(wg, wg, 1);
                }
            }
        }
    }
}
