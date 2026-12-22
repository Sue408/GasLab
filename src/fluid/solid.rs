use bytemuck::{Pod, Zeroable};

use crate::fluid::fields::FluidBuffers;
use crate::fluid::pipelines::{buf_entry, make_compute, storage_entry, uniform_entry};
use crate::tool::SolidShapeKind;

pub const MAX_SOLID_SHAPES: usize = 64;
pub const DEFAULT_DRAG_TAU_SEC: f32 = 0.004;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
pub struct ShapeGpu {
    pub geom: [f32; 4], // [cx, cy, hx, hy]
    pub meta: [u32; 4], // [kind: 0=none/1=circle/2=rect, flags: bit0=selected, vel_x_bits, vel_y_bits]
}

impl ShapeGpu {
    pub const fn none() -> Self {
        Self {
            geom: [0.0; 4],
            meta: [0; 4],
        }
    }

    pub fn circle(cx: f32, cy: f32, radius: f32) -> Self {
        let r = radius.clamp(0.012, 0.45);
        Self {
            geom: [cx.clamp(0.0, 1.0), cy.clamp(0.0, 1.0), r, r],
            meta: [1, 0, 0, 0],
        }
    }

    pub fn rect_from_corners(a: [f32; 2], b: [f32; 2]) -> Self {
        let x0 = a[0].min(b[0]).clamp(0.0, 1.0);
        let x1 = a[0].max(b[0]).clamp(0.0, 1.0);
        let y0 = a[1].min(b[1]).clamp(0.0, 1.0);
        let y1 = a[1].max(b[1]).clamp(0.0, 1.0);
        let cx = 0.5 * (x0 + x1);
        let cy = 0.5 * (y0 + y1);
        let hx = (0.5 * (x1 - x0)).clamp(0.012, 0.45);
        let hy = (0.5 * (y1 - y0)).clamp(0.012, 0.45);
        Self {
            geom: [cx, cy, hx, hy],
            meta: [2, 0, 0, 0],
        }
    }

    pub fn from_drag(kind: SolidShapeKind, origin: [f32; 2], current: [f32; 2]) -> Option<Self> {
        let dx = current[0] - origin[0];
        let dy = current[1] - origin[1];
        match kind {
            SolidShapeKind::Circle => {
                let r = (dx * dx + dy * dy).sqrt();
                if r < 0.008 {
                    return None;
                }
                Some(Self::circle(origin[0], origin[1], r))
            }
            SolidShapeKind::Rect => {
                if dx.abs() < 0.01 && dy.abs() < 0.01 {
                    return None;
                }
                Some(Self::rect_from_corners(origin, current))
            }
        }
    }

    pub fn signed_distance(self, uv: [f32; 2]) -> f32 {
        let px = uv[0] - self.geom[0];
        let py = uv[1] - self.geom[1];
        match self.meta[0] {
            1 => (px * px + py * py).sqrt() - self.geom[2],
            2 => {
                let qx = px.abs() - self.geom[2];
                let qy = py.abs() - self.geom[3];
                let out_len = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
                out_len + qx.max(qy).min(0.0)
            }
            _ => 1e6,
        }
    }

    pub fn contains(self, uv: [f32; 2]) -> bool {
        self.signed_distance(uv) <= 0.0
    }

    pub fn is_circle(self) -> bool {
        self.meta[0] == 1
    }

    pub fn center(self) -> [f32; 2] {
        [self.geom[0], self.geom[1]]
    }

    pub fn set_center(&mut self, uv: [f32; 2]) {
        self.geom[0] = uv[0].clamp(0.02, 0.98);
        self.geom[1] = uv[1].clamp(0.02, 0.98);
    }

    pub fn set_radius(&mut self, r: f32) {
        let clamped = r.clamp(0.012, 0.45);
        self.geom[2] = clamped;
        self.geom[3] = clamped;
    }

    pub fn set_half_extents(&mut self, hx: f32, hy: f32) {
        self.geom[2] = hx.clamp(0.012, 0.45);
        self.geom[3] = hy.clamp(0.012, 0.45);
    }

    pub fn adjust_size(&mut self, delta: f32) {
        if self.is_circle() {
            self.set_radius(self.geom[2] + delta);
        } else {
            self.set_half_extents(self.geom[2] + delta, self.geom[3] + delta);
        }
    }

    pub fn set_selected(&mut self, selected: bool) {
        if selected {
            self.meta[1] |= 1;
        } else {
            self.meta[1] &= !1;
        }
    }

    pub fn velocity(self) -> [f32; 2] {
        [f32::from_bits(self.meta[2]), f32::from_bits(self.meta[3])]
    }

    pub fn set_velocity(&mut self, vel: [f32; 2]) {
        self.meta[2] = vel[0].clamp(-3.5, 3.5).to_bits();
        self.meta[3] = vel[1].clamp(-3.5, 3.5).to_bits();
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SolidUniform {
    pub vel_n: u32,
    pub tracer_n: u32,
    pub dt: f32,
    pub dx: f32,
    pub tau_land: f32,
    pub tau_drag: f32,
    pub shape_count: u32,
    pub moving_flag: u32, // bit0 = at least one shape has non-zero drag velocity
    pub preview: ShapeGpu,
    pub shapes: [ShapeGpu; MAX_SOLID_SHAPES],
}

impl Default for SolidUniform {
    fn default() -> Self {
        Self {
            vel_n: 256,
            tracer_n: 512,
            dt: 1.0 / 120.0,
            dx: 1.0 / 256.0,
            tau_land: 0.08,
            tau_drag: DEFAULT_DRAG_TAU_SEC,
            shape_count: 0,
            moving_flag: 0,
            preview: ShapeGpu::none(),
            shapes: [ShapeGpu::none(); MAX_SOLID_SHAPES],
        }
    }
}

impl SolidUniform {
    pub fn from_shapes(
        vel_n: u32,
        tracer_n: u32,
        dt: f32,
        tau_land_sec: f32,
        shapes: &[ShapeGpu],
        preview: Option<ShapeGpu>,
    ) -> Self {
        let has_moving = shapes.iter().take(MAX_SOLID_SHAPES).any(|s| {
            let v = s.velocity();
            v[0] * v[0] + v[1] * v[1] > 1e-6
        });
        let mut out = Self {
            vel_n,
            tracer_n,
            dt,
            dx: 1.0 / vel_n as f32,
            tau_land: tau_land_sec.clamp(0.02, 0.30),
            tau_drag: DEFAULT_DRAG_TAU_SEC,
            shape_count: shapes.len().min(MAX_SOLID_SHAPES) as u32,
            moving_flag: u32::from(has_moving),
            preview: preview.unwrap_or_else(ShapeGpu::none),
            shapes: [ShapeGpu::none(); MAX_SOLID_SHAPES],
        };
        for (dst, &src) in out.shapes.iter_mut().zip(shapes.iter()) {
            *dst = src;
        }
        out
    }
}

pub struct SolidPipelines {
    pub advance_solid: wgpu::ComputePipeline,
    pub apply_drag: wgpu::ComputePipeline,
    pub cleanup_vel_fields: wgpu::ComputePipeline,
    pub cleanup_tracer: wgpu::ComputePipeline,
    pub bgs: [[wgpu::BindGroup; 2]; 2],
}

impl SolidPipelines {
    pub fn new(
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        solid_uniform_buf: &wgpu::Buffer,
    ) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("solid-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, false), // solid_fraction
                storage_entry(2, false), // u
                storage_entry(3, false), // v
                storage_entry(4, false), // p
                storage_entry(5, false), // temp
                storage_entry(6, false), // omega
                storage_entry(7, false), // tracer
            ],
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("solid-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/solid.wgsl").into()),
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("solid-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let advance_solid = make_compute(
            device,
            "advance-solid",
            &pl,
            &module,
            "advance_solid_fraction",
        );
        let apply_drag = make_compute(device, "apply-solid-drag", &pl, &module, "apply_solid_drag");
        let cleanup_vel_fields = make_compute(
            device,
            "cleanup-solid-vel",
            &pl,
            &module,
            "cleanup_inside_solid",
        );
        let cleanup_tracer = make_compute(
            device,
            "cleanup-solid-tracer",
            &pl,
            &module,
            "cleanup_tracer_solid",
        );

        let u_pair = [&buffers.u.a, &buffers.u.b];
        let v_pair = [&buffers.v.a, &buffers.v.b];
        let temp_pair = [&buffers.temperature.a, &buffers.temperature.b];
        let tracer_pair = [&buffers.tracer.a, &buffers.tracer.b];

        let bgs = std::array::from_fn(|vs| {
            std::array::from_fn(|ts| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("solid-bg"),
                    layout: &bgl,
                    entries: &[
                        buf_entry(0, solid_uniform_buf),
                        buf_entry(1, &buffers.solid_fraction),
                        buf_entry(2, u_pair[vs]),
                        buf_entry(3, v_pair[vs]),
                        buf_entry(4, &buffers.p),
                        buf_entry(5, temp_pair[vs]),
                        buf_entry(6, &buffers.omega),
                        buf_entry(7, tracer_pair[ts]),
                    ],
                })
            })
        });

        Self {
            advance_solid,
            apply_drag,
            cleanup_vel_fields,
            cleanup_tracer,
            bgs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solid_uniform_matches_wgsl_alignment() {
        assert_eq!(std::mem::size_of::<ShapeGpu>(), 32);
        assert_eq!(std::mem::size_of::<SolidUniform>(), 32 + 32 + 64 * 32);
    }

    #[test]
    fn shape_hit_test_matches_circle_and_rect() {
        let c = ShapeGpu::circle(0.5, 0.5, 0.1);
        assert!(c.contains([0.5, 0.5]));
        assert!(c.contains([0.59, 0.5]));
        assert!(!c.contains([0.62, 0.5]));

        let r = ShapeGpu::rect_from_corners([0.2, 0.3], [0.4, 0.6]);
        assert!(r.contains([0.3, 0.45]));
        assert!(!r.contains([0.19, 0.45]));
    }
}
