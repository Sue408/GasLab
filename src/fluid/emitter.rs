use bytemuck::{Pod, Zeroable};

use crate::fluid::fields::FluidBuffers;
use crate::fluid::pipelines::{
    buf_entry, make_bg, make_bgl, make_compute, make_pl, make_wgsl, storage_entry, uniform_entry,
};

pub const MAX_EMITTERS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum EmitterKind {
    Nozzle = 1,
    Fan = 2,
    Heat = 3,
    Cool = 4,
}

impl EmitterKind {
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Nozzle),
            2 => Some(Self::Fan),
            3 => Some(Self::Heat),
            4 => Some(Self::Cool),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Nozzle => "Nozzle",
            Self::Fan => "Fan",
            Self::Heat => "Heater",
            Self::Cool => "Cooler",
        }
    }
}

/// GPU-ready persistent interior emitter (48 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
pub struct EmitterGpu {
    /// `[cx, cy, dir_x, dir_y]` in `[0, 1]^2` UV space. `dir` is zero for omnidirectional sources.
    pub pos_dir: [f32; 4],
    /// `[oklab_L, oklab_a, oklab_b, strength]` (color used by Nozzle).
    pub color_strength: [f32; 4],
    /// `[radius_uv, kind_as_f32 (0=none,1=nozzle,2=fan,3=heat,4=cool), 0.0, 0.0]`.
    pub meta: [f32; 4],
}

impl EmitterGpu {
    pub const fn none() -> Self {
        Self {
            pos_dir: [0.0; 4],
            color_strength: [0.0; 4],
            meta: [0.0; 4],
        }
    }

    pub fn new(
        kind: EmitterKind,
        pos_uv: [f32; 2],
        dir: [f32; 2],
        radius_uv: f32,
        strength: f32,
        color_oklab: [f32; 3],
    ) -> Self {
        let cx = pos_uv[0].clamp(0.02, 0.98);
        let cy = pos_uv[1].clamp(0.02, 0.98);
        let len = (dir[0] * dir[0] + dir[1] * dir[1]).sqrt();
        let (dx, dy) = if len > 1e-4 {
            (dir[0] / len, dir[1] / len)
        } else {
            (0.0, 0.0)
        };
        Self {
            pos_dir: [cx, cy, dx, dy],
            color_strength: [
                color_oklab[0],
                color_oklab[1],
                color_oklab[2],
                strength.clamp(0.05, 1.0),
            ],
            meta: [radius_uv.clamp(0.008, 0.16), kind as u32 as f32, 0.0, 0.0],
        }
    }

    /// Build an emitter from an LMB click-or-drag gesture.
    pub fn from_drag(
        kind: EmitterKind,
        origin: [f32; 2],
        current: [f32; 2],
        radius_uv: f32,
        strength: f32,
        color_oklab: [f32; 3],
    ) -> Self {
        let dx = current[0] - origin[0];
        let dy = current[1] - origin[1];
        let dist = (dx * dx + dy * dy).sqrt();
        let dir = match kind {
            EmitterKind::Nozzle => {
                if dist >= 0.015 {
                    [dx / dist, dy / dist]
                } else {
                    [0.0, 0.0]
                }
            }
            EmitterKind::Fan => {
                if dist >= 0.012 {
                    [dx / dist, dy / dist]
                } else {
                    [1.0, 0.0]
                }
            }
            EmitterKind::Heat | EmitterKind::Cool => [0.0, 0.0],
        };
        Self::new(kind, origin, dir, radius_uv, strength, color_oklab)
    }

    pub fn kind(self) -> Option<EmitterKind> {
        EmitterKind::from_u32(self.meta[1].round() as u32)
    }

    pub fn pos(self) -> [f32; 2] {
        [self.pos_dir[0], self.pos_dir[1]]
    }

    pub fn dir(self) -> [f32; 2] {
        [self.pos_dir[2], self.pos_dir[3]]
    }

    pub fn radius_uv(self) -> f32 {
        self.meta[0]
    }

    pub fn contains(self, uv: [f32; 2]) -> bool {
        let dx = uv[0] - self.pos_dir[0];
        let dy = uv[1] - self.pos_dir[1];
        let hit_r = self.meta[0].max(0.022);
        dx * dx + dy * dy <= hit_r * hit_r
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct EmitterUniform {
    pub vel_n: u32,
    pub tracer_n: u32,
    pub dt: f32,
    pub count: u32,
    pub emitters: [EmitterGpu; MAX_EMITTERS],
}

impl Default for EmitterUniform {
    fn default() -> Self {
        Self {
            vel_n: 512,
            tracer_n: 1024,
            dt: 1.0 / 120.0,
            count: 0,
            emitters: [EmitterGpu::none(); MAX_EMITTERS],
        }
    }
}

impl EmitterUniform {
    pub fn from_emitters(vel_n: u32, tracer_n: u32, dt: f32, emitters: &[EmitterGpu]) -> Self {
        let mut out = Self {
            vel_n,
            tracer_n,
            dt,
            count: emitters.len().min(MAX_EMITTERS) as u32,
            emitters: [EmitterGpu::none(); MAX_EMITTERS],
        };
        for (dst, &src) in out.emitters.iter_mut().zip(emitters.iter()) {
            *dst = src;
        }
        out
    }
}

pub struct EmitterPipelines {
    pub apply_vel: wgpu::ComputePipeline,
    pub apply_tracer: wgpu::ComputePipeline,
    pub apply_temp: wgpu::ComputePipeline,
    pub bgs: [[wgpu::BindGroup; 2]; 2],
}

impl EmitterPipelines {
    pub fn new(
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        emitter_uniform_buf: &wgpu::Buffer,
    ) -> Self {
        let bgl = make_bgl(
            device,
            "emitter-bgl",
            &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        );
        let module = make_wgsl(
            device,
            "emitter-shader",
            include_str!("shaders/emitters.wgsl"),
        );
        let pl = make_pl(device, "emitter-pl", &[Some(&bgl)]);

        let apply_vel = make_compute(device, "emitter-vel", &pl, &module, "apply_emitter_vel");
        let apply_tracer = make_compute(
            device,
            "emitter-tracer",
            &pl,
            &module,
            "apply_emitter_tracer",
        );
        let apply_temp = make_compute(device, "emitter-temp", &pl, &module, "apply_emitter_temp");

        let u_pair = [&buffers.u.a, &buffers.u.b];
        let v_pair = [&buffers.v.a, &buffers.v.b];
        let t_pair = [&buffers.tracer.a, &buffers.tracer.b];
        let temp_pair = [&buffers.temperature.a, &buffers.temperature.b];

        let bgs = std::array::from_fn(|vs| {
            std::array::from_fn(|ts| {
                make_bg(
                    device,
                    "emitter-bg",
                    &bgl,
                    &[
                        buf_entry(0, emitter_uniform_buf),
                        buf_entry(1, u_pair[vs]),
                        buf_entry(2, v_pair[vs]),
                        buf_entry(3, t_pair[ts]),
                        buf_entry(4, temp_pair[vs]),
                    ],
                )
            })
        });

        Self {
            apply_vel,
            apply_tracer,
            apply_temp,
            bgs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emitter_uniform_matches_wgsl_layout() {
        assert_eq!(std::mem::size_of::<EmitterGpu>(), 48);
        assert_eq!(
            std::mem::size_of::<EmitterUniform>(),
            16 + MAX_EMITTERS * 48
        );
    }

    #[test]
    fn emitter_drag_rules_and_hit_test() {
        // Click nozzle is passive (zero dir); dragged nozzle is directional.
        let passive = EmitterGpu::from_drag(
            EmitterKind::Nozzle,
            [0.3, 0.5],
            [0.302, 0.5],
            0.02,
            0.6,
            [0.8, 0.0, 0.0],
        );
        assert_eq!(passive.dir(), [0.0, 0.0]);
        assert!(passive.contains([0.31, 0.5]));
        assert!(!passive.contains([0.4, 0.5]));

        let jet = EmitterGpu::from_drag(
            EmitterKind::Nozzle,
            [0.3, 0.5],
            [0.4, 0.5],
            0.02,
            0.6,
            [0.8, 0.0, 0.0],
        );
        assert!((jet.dir()[0] - 1.0).abs() < 1e-5);
        assert!(jet.dir()[1].abs() < 1e-5);

        // Click fan defaults to blowing right (+x).
        let click_fan = EmitterGpu::from_drag(
            EmitterKind::Fan,
            [0.5, 0.5],
            [0.5, 0.5],
            0.03,
            0.8,
            [0.0; 3],
        );
        assert_eq!(click_fan.dir(), [1.0, 0.0]);
    }
}
