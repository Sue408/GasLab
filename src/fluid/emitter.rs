use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::fluid::fields::FluidBuffers;
use crate::fluid::pipelines::{
    buf_entry, make_bg, make_bgl, make_compute, make_pl, make_wgsl, storage_entry, uniform_entry,
};

pub const MAX_EMITTERS: usize = 32;
pub const MAX_MATTER_RATE: f32 = 2.5;
pub const MAX_HEAT_POWER: f32 = 3.0;
pub const MAX_JET_POWER: f32 = 2.5;
pub const EMITTER_RADIUS_UV_MIN: f32 = 0.008;
pub const EMITTER_RADIUS_UV_MAX: f32 = 0.16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MatterKind {
    None = 0,
    Smoke = 1,
    Fuel = 2,
}

impl MatterKind {
    pub const fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Smoke,
            2 => Self::Fuel,
            _ => Self::None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Smoke => "Smoke",
            Self::Fuel => "Fuel",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThermalMode {
    Off,
    Heat,
    Cool,
}

impl ThermalMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Heat => "Heat",
            Self::Cool => "Cool",
        }
    }
}

/// GPU-ready orthogonal 3-channel interior emitter (48 bytes, 16-byte aligned).
/// Channels combine freely: Matter (None/Smoke/Fuel) x Thermal (Off/Heat/Cool) x Jet (0..MAX_JET_POWER).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, Default, Serialize, Deserialize)]
pub struct EmitterGpu {
    /// `[cx, cy, jet_vx, jet_vy]`: jet vector length = jet power in `[0, MAX_JET_POWER]`.
    pub pos_dir: [f32; 4],
    /// `[oklab_L, oklab_a, oklab_b, matter_rate]` (`matter_rate` in `[0, MAX_MATTER_RATE]`).
    pub color_rate: [f32; 4],
    /// `[radius_uv, matter_kind (0=none,1=smoke,2=fuel), signed_heat (-MAX..+MAX), active_flag]`.
    pub geom_heat: [f32; 4],
}

impl EmitterGpu {
    pub const fn none() -> Self {
        Self {
            pos_dir: [0.0; 4],
            color_rate: [0.0; 4],
            geom_heat: [0.0; 4],
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build(
        pos_uv: [f32; 2],
        dir: [f32; 2],
        jet_power: f32,
        radius_uv: f32,
        matter: MatterKind,
        matter_rate: f32,
        color_oklab: [f32; 3],
        signed_heat: f32,
    ) -> Self {
        let cx = pos_uv[0].clamp(0.02, 0.98);
        let cy = pos_uv[1].clamp(0.02, 0.98);
        let jp = jet_power.clamp(0.0, MAX_JET_POWER);
        let len = (dir[0] * dir[0] + dir[1] * dir[1]).sqrt();
        let (jx, jy) = if jp > 1e-4 && len > 1e-4 {
            (dir[0] / len * jp, dir[1] / len * jp)
        } else {
            (0.0, 0.0)
        };
        let mr = if matter == MatterKind::None {
            0.0
        } else {
            matter_rate.clamp(0.0, MAX_MATTER_RATE)
        };
        Self {
            pos_dir: [cx, cy, jx, jy],
            color_rate: [color_oklab[0], color_oklab[1], color_oklab[2], mr],
            geom_heat: [
                radius_uv.clamp(EMITTER_RADIUS_UV_MIN, EMITTER_RADIUS_UV_MAX),
                matter as u32 as f32,
                signed_heat.clamp(-MAX_HEAT_POWER, MAX_HEAT_POWER),
                1.0,
            ],
        }
    }

    pub fn smoke(pos: [f32; 2], r: f32, rate: f32, col: [f32; 3]) -> Self {
        Self::build(pos, [0.0; 2], 0.0, r, MatterKind::Smoke, rate, col, 0.0)
    }

    pub fn smoke_jet(
        pos: [f32; 2],
        dir: [f32; 2],
        jet: f32,
        r: f32,
        rate: f32,
        col: [f32; 3],
    ) -> Self {
        Self::build(pos, dir, jet, r, MatterKind::Smoke, rate, col, 0.0)
    }

    pub fn fuel_jet(pos: [f32; 2], dir: [f32; 2], jet: f32, r: f32, rate: f32) -> Self {
        Self::build(pos, dir, jet, r, MatterKind::Fuel, rate, [0.0; 3], 0.0)
    }

    pub fn fan(pos: [f32; 2], dir: [f32; 2], jet: f32, r: f32) -> Self {
        Self::build(pos, dir, jet, r, MatterKind::None, 0.0, [0.0; 3], 0.0)
    }

    pub fn thermal(pos: [f32; 2], r: f32, signed_heat: f32) -> Self {
        Self::build(
            pos,
            [0.0; 2],
            0.0,
            r,
            MatterKind::None,
            0.0,
            [0.0; 3],
            signed_heat,
        )
    }

    /// Build from an LMB click-or-drag gesture using current channel settings.
    #[allow(clippy::too_many_arguments)]
    pub fn from_drag(
        origin: [f32; 2],
        current: [f32; 2],
        radius_uv: f32,
        matter: MatterKind,
        matter_rate: f32,
        color_oklab: [f32; 3],
        signed_heat: f32,
        default_jet: f32,
    ) -> Self {
        let dx = current[0] - origin[0];
        let dy = current[1] - origin[1];
        let dist = (dx * dx + dy * dy).sqrt();
        let (dir, jet) = if dist >= 0.014 {
            ([dx / dist, dy / dist], default_jet.max(0.55))
        } else if default_jet > 1e-4 {
            ([1.0, 0.0], default_jet)
        } else {
            ([0.0, 0.0], 0.0)
        };
        Self::build(
            origin,
            dir,
            jet,
            radius_uv,
            matter,
            matter_rate,
            color_oklab,
            signed_heat,
        )
    }

    pub fn is_active(self) -> bool {
        self.geom_heat[3] > 0.5
    }
    pub fn is_rainbow(self) -> bool {
        self.geom_heat[3] > 1.5
    }
    pub fn set_rainbow(&mut self, on: bool) {
        if self.is_active() {
            self.geom_heat[3] = if on { 2.0 } else { 1.0 };
        }
    }
    pub fn with_rainbow(mut self, on: bool) -> Self {
        self.set_rainbow(on);
        self
    }
    pub fn color_rgb_u8(self) -> [u8; 3] {
        let s = crate::fluid::fields::oklab_to_srgb([
            self.color_rate[0],
            self.color_rate[1],
            self.color_rate[2],
        ]);
        [
            (s[0] * 255.0).round() as u8,
            (s[1] * 255.0).round() as u8,
            (s[2] * 255.0).round() as u8,
        ]
    }
    pub fn pos(self) -> [f32; 2] {
        [self.pos_dir[0], self.pos_dir[1]]
    }
    pub fn jet_vec(self) -> [f32; 2] {
        [self.pos_dir[2], self.pos_dir[3]]
    }
    pub fn jet_power(self) -> f32 {
        let [jx, jy] = self.jet_vec();
        (jx * jx + jy * jy).sqrt()
    }
    pub fn dir_unit(self) -> [f32; 2] {
        let [jx, jy] = self.jet_vec();
        let len = (jx * jx + jy * jy).sqrt();
        if len > 1e-4 {
            [jx / len, jy / len]
        } else {
            [0.0, 0.0]
        }
    }
    pub fn is_directional(self) -> bool {
        self.jet_power() > 1e-4
    }
    pub fn radius_uv(self) -> f32 {
        self.geom_heat[0]
    }
    pub fn matter(self) -> MatterKind {
        MatterKind::from_u32(self.geom_heat[1].round() as u32)
    }
    pub fn matter_rate(self) -> f32 {
        self.color_rate[3]
    }
    pub fn signed_heat(self) -> f32 {
        self.geom_heat[2]
    }

    pub fn thermal_mode(self) -> ThermalMode {
        let h = self.signed_heat();
        if h > 1e-4 {
            ThermalMode::Heat
        } else if h < -1e-4 {
            ThermalMode::Cool
        } else {
            ThermalMode::Off
        }
    }

    pub fn summary_label(self) -> String {
        let mut parts = Vec::new();
        match self.matter() {
            MatterKind::Smoke => parts.push("Smoke"),
            MatterKind::Fuel => parts.push("Fuel"),
            MatterKind::None => {}
        }
        match self.thermal_mode() {
            ThermalMode::Heat => parts.push("Heat"),
            ThermalMode::Cool => parts.push("Cool"),
            ThermalMode::Off => {}
        }
        if self.is_directional() {
            parts.push("Jet");
        }
        if parts.is_empty() {
            "Idle".to_owned()
        } else {
            parts.join(" + ")
        }
    }

    pub fn set_pos(&mut self, uv: [f32; 2]) {
        self.pos_dir[0] = uv[0].clamp(0.02, 0.98);
        self.pos_dir[1] = uv[1].clamp(0.02, 0.98);
    }

    pub fn set_jet_dir(&mut self, dir: [f32; 2]) {
        let pwr = self.jet_power().max(0.5);
        let len = (dir[0] * dir[0] + dir[1] * dir[1]).sqrt();
        if len > 1e-4 {
            self.pos_dir[2] = dir[0] / len * pwr;
            self.pos_dir[3] = dir[1] / len * pwr;
        }
    }

    pub fn set_jet_power(&mut self, power: f32) {
        let p = power.clamp(0.0, MAX_JET_POWER);
        if p <= 1e-4 {
            self.pos_dir[2] = 0.0;
            self.pos_dir[3] = 0.0;
        } else {
            let [ux, uy] = self.dir_unit();
            let (dx, dy) = if ux * ux + uy * uy > 1e-4 {
                (ux, uy)
            } else {
                (1.0, 0.0)
            };
            self.pos_dir[2] = dx * p;
            self.pos_dir[3] = dy * p;
        }
    }

    pub fn angle_deg(self) -> f32 {
        let [ux, uy] = self.dir_unit();
        if ux * ux + uy * uy <= 1e-4 {
            return 0.0;
        }
        uy.atan2(ux).to_degrees().rem_euclid(360.0)
    }

    pub fn set_angle_deg(&mut self, deg: f32) {
        let p = self.jet_power();
        if p <= 1e-4 {
            return;
        }
        let rad = deg.to_radians();
        self.pos_dir[2] = rad.cos() * p;
        self.pos_dir[3] = rad.sin() * p;
    }

    pub fn set_radius_uv(&mut self, r: f32) {
        self.geom_heat[0] = r.clamp(EMITTER_RADIUS_UV_MIN, EMITTER_RADIUS_UV_MAX);
    }

    pub fn set_matter(&mut self, kind: MatterKind, default_rate: f32) {
        self.geom_heat[1] = kind as u32 as f32;
        if kind == MatterKind::None {
            self.color_rate[3] = 0.0;
        } else if self.color_rate[3] <= 1e-4 {
            self.color_rate[3] = default_rate.clamp(0.1, MAX_MATTER_RATE);
        }
    }

    pub fn set_matter_rate(&mut self, rate: f32) {
        self.color_rate[3] = rate.clamp(0.0, MAX_MATTER_RATE);
    }

    pub fn set_color_oklab(&mut self, oklab: [f32; 3]) {
        self.color_rate[0] = oklab[0];
        self.color_rate[1] = oklab[1];
        self.color_rate[2] = oklab[2];
    }

    pub fn set_signed_heat(&mut self, heat: f32) {
        self.geom_heat[2] = heat.clamp(-MAX_HEAT_POWER, MAX_HEAT_POWER);
    }

    pub fn aim_handle_uv(self, sim_side_pt: f32) -> Option<[f32; 2]> {
        if !self.is_directional() {
            return None;
        }
        let [cx, cy] = self.pos();
        let [ux, uy] = self.dir_unit();
        let shaft = self.geom_heat[0].max(6.0 / sim_side_pt.max(1.0)) + 12.0 / sim_side_pt.max(1.0);
        Some([cx + ux * shaft, cy + uy * shaft])
    }

    pub fn hits_aim_handle(self, uv: [f32; 2], sim_side_pt: f32) -> bool {
        let Some(tip) = self.aim_handle_uv(sim_side_pt) else {
            return false;
        };
        let dx = uv[0] - tip[0];
        let dy = uv[1] - tip[1];
        let hit_r = (14.0 / sim_side_pt.max(1.0)).max(0.020);
        dx * dx + dy * dy <= hit_r * hit_r
    }

    pub fn contains(self, uv: [f32; 2]) -> bool {
        let dx = uv[0] - self.pos_dir[0];
        let dy = uv[1] - self.pos_dir[1];
        let hit_r = self.geom_heat[0].max(0.022);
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
        assert!(
            emitters.len() <= MAX_EMITTERS,
            "emitter count {} exceeds MAX_EMITTERS {}",
            emitters.len(),
            MAX_EMITTERS
        );
        let mut out = Self {
            vel_n,
            tracer_n,
            dt,
            count: emitters.len() as u32,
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
    pub f16: Option<EmitterF16>,
}

pub struct EmitterF16 {
    pub apply_vel: wgpu::ComputePipeline,
    pub apply_tracer: wgpu::ComputePipeline,
    pub apply_temp: wgpu::ComputePipeline,
    pub bgs: [[wgpu::BindGroup; 2]; 2],
}

impl EmitterPipelines {
    pub fn new(
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        params_buf: &wgpu::Buffer,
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
                uniform_entry(5),
            ],
        );
        let module = make_wgsl(
            device,
            "emitter-shader",
            &crate::fluid::tracer_f16::emitters_shader(false),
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
                        buf_entry(5, params_buf),
                    ],
                )
            })
        });

        let f16 = if device.features().contains(wgpu::Features::SHADER_F16) {
            let module = make_wgsl(
                device,
                "emitter-f16-shader",
                &crate::fluid::tracer_f16::emitters_shader(true),
            );
            let apply_vel =
                make_compute(device, "emitter-vel-f16", &pl, &module, "apply_emitter_vel");
            let apply_tracer = make_compute(
                device,
                "emitter-tracer-f16",
                &pl,
                &module,
                "apply_emitter_tracer",
            );
            let apply_temp = make_compute(
                device,
                "emitter-temp-f16",
                &pl,
                &module,
                "apply_emitter_temp",
            );
            let t16_pair = [&buffers.tracer_f16.a, &buffers.tracer_f16.b];
            let bgs = std::array::from_fn(|vs| {
                std::array::from_fn(|ts| {
                    make_bg(
                        device,
                        "emitter-f16-bg",
                        &bgl,
                        &[
                            buf_entry(0, emitter_uniform_buf),
                            buf_entry(1, u_pair[vs]),
                            buf_entry(2, v_pair[vs]),
                            buf_entry(3, t16_pair[ts]),
                            buf_entry(4, temp_pair[vs]),
                            buf_entry(5, params_buf),
                        ],
                    )
                })
            });
            Some(EmitterF16 {
                apply_vel,
                apply_tracer,
                apply_temp,
                bgs,
            })
        } else {
            None
        };

        Self {
            apply_vel,
            apply_tracer,
            apply_temp,
            bgs,
            f16,
        }
    }
}
