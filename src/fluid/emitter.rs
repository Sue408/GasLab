use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::config::SolverMode;
use crate::fluid::fields::FluidBuffers;
use crate::fluid::pipelines::{
    buf_entry, make_bg, make_bgl, make_compute, make_pl, make_wgsl, storage_entry, uniform_entry,
};

pub const MAX_EMITTERS: usize = 32;
pub const MAX_MATTER_RATE: f32 = 2.5;
pub const MAX_HEAT_POWER: f32 = 3.0;
pub const MAX_JET_POWER: f32 = 2.5;
pub const MAX_MOD_FREQ: f32 = 12.0;
pub const MOD_FREQ_MIN: f32 = 0.15;
pub const MOD_FREQ_DEFAULT: f32 = 2.0;
pub const MOD_FREQ_ACOUSTIC_DEFAULT: f32 = 6.0;
pub const MOD_DUTY_MIN: f32 = 0.05;
pub const MOD_DUTY_MAX: f32 = 0.95;
pub const MOD_DUTY_DEFAULT: f32 = 0.30;
pub const EMITTER_RADIUS_UV_MIN: f32 = 0.008;
pub const EMITTER_RADIUS_UV_MAX: f32 = 0.16;
/// Simulation-time window during which a one-shot emitter fires after arming (placement,
/// mode change, or simulation reset).
pub const ONE_SHOT_IGNITE_WINDOW: f32 = 0.13;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum EmitterModMode {
    #[default]
    Continuous = 0,
    OneShot = 1,
    Pulse = 2,
    Acoustic = 3,
}

impl EmitterModMode {
    pub const ALL: [Self; 4] = [Self::Continuous, Self::OneShot, Self::Pulse, Self::Acoustic];

    pub const fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::OneShot,
            2 => Self::Pulse,
            3 => Self::Acoustic,
            _ => Self::Continuous,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Continuous => "Always",
            Self::OneShot => "1-Shot",
            Self::Pulse => "Pulse",
            Self::Acoustic => "Sound",
        }
    }
}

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

/// GPU-ready orthogonal 3-channel interior emitter (80 bytes, 16-byte aligned).
/// Channels combine freely: Matter (None/Smoke/Fuel) x Thermal (Off/Heat/Cool) x Jet (0..MAX_JET_POWER),
/// with optional time modulation (`mod_ctrl`: Continuous / One-Shot / Pulse / Acoustic Sine).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default, Serialize, Deserialize)]
pub struct EmitterGpu {
    /// `[cx, cy, jet_vx, jet_vy]`: jet vector length = jet power in `[0, MAX_JET_POWER]`.
    pub pos_dir: [f32; 4],
    /// `[oklab_L, oklab_a, oklab_b, matter_rate]` (`matter_rate` in `[0, MAX_MATTER_RATE]`).
    pub color_rate: [f32; 4],
    /// `[radius_uv, matter_kind (0=none,1=smoke,2=fuel), signed_heat (-MAX..+MAX), active_flag (1=on,2=rainbow)]`.
    pub geom_heat: [f32; 4],
    /// `[mod_mode (0=const,1=one_shot,2=pulse,3=acoustic), freq, phase_turns (0..1), duty (0.05..0.95)]`.
    #[serde(default)]
    pub mod_ctrl: [f32; 4],
    /// Runtime-only `[one_shot_start_sim_time, 0, 0, 0]`; excluded from serialized projects.
    #[serde(skip)]
    pub mod_extra: [f32; 4],
}

impl PartialEq for EmitterGpu {
    fn eq(&self, other: &Self) -> bool {
        self.pos_dir == other.pos_dir
            && self.color_rate == other.color_rate
            && self.geom_heat == other.geom_heat
            && self.mod_ctrl == other.mod_ctrl
    }
}

pub fn normalize_mod_freq(raw: f32) -> f32 {
    if raw <= 1e-4 {
        MOD_FREQ_DEFAULT
    } else {
        raw.clamp(MOD_FREQ_MIN, MAX_MOD_FREQ)
    }
}

pub fn normalize_mod_duty(raw: f32) -> f32 {
    if raw <= 1e-4 {
        MOD_DUTY_DEFAULT
    } else {
        raw.clamp(MOD_DUTY_MIN, MOD_DUTY_MAX)
    }
}

/// Emitter modulation defaults/bounds injected into both emitter shaders from this single source.
pub fn inject_mod_wgsl(src: &str) -> String {
    const MARKER: &str = "// __EMITTER_MOD_CONSTS__";
    assert!(
        src.contains(MARKER),
        "shader is missing // __EMITTER_MOD_CONSTS__ marker"
    );
    let block = format!(
        "const MOD_FREQ_MIN: f32 = {MOD_FREQ_MIN:?};\n\
         const MOD_FREQ_MAX: f32 = {MAX_MOD_FREQ:?};\n\
         const MOD_FREQ_DEFAULT: f32 = {MOD_FREQ_DEFAULT:?};\n\
         const MOD_DUTY_MIN: f32 = {MOD_DUTY_MIN:?};\n\
         const MOD_DUTY_MAX: f32 = {MOD_DUTY_MAX:?};\n\
         const MOD_DUTY_DEFAULT: f32 = {MOD_DUTY_DEFAULT:?};\n\
         fn emitter_mod_freq(raw: f32) -> f32 {{\n\
             if raw <= 1e-4 {{ return MOD_FREQ_DEFAULT; }}\n\
             return clamp(raw, MOD_FREQ_MIN, MOD_FREQ_MAX);\n\
         }}\n\
         fn emitter_mod_duty(raw: f32) -> f32 {{\n\
             if raw <= 1e-4 {{ return MOD_DUTY_DEFAULT; }}\n\
             return clamp(raw, MOD_DUTY_MIN, MOD_DUTY_MAX);\n\
         }}\n"
    );
    src.replacen(MARKER, &block, 1)
}

impl EmitterGpu {
    pub const fn none() -> Self {
        Self {
            pos_dir: [0.0; 4],
            color_rate: [0.0; 4],
            geom_heat: [0.0; 4],
            mod_ctrl: [0.0; 4],
            mod_extra: [0.0; 4],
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
            mod_ctrl: [0.0, MOD_FREQ_DEFAULT, 0.0, MOD_DUTY_DEFAULT],
            mod_extra: [0.0; 4],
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

    /// Cold pressurized premixed fuel injector (Fuel + Cool). In Supersonic mode it behaves as
    /// a back-pressure-gated micro-injector that refills cold unburned fuel in low-pressure wakes
    /// and closes cleanly when a high-pressure detonation shock sweeps over it.
    pub fn cold_fuel_jet(
        pos: [f32; 2],
        dir: [f32; 2],
        jet: f32,
        r: f32,
        rate: f32,
        cool_power: f32,
    ) -> Self {
        Self::build(
            pos,
            dir,
            jet,
            r,
            MatterKind::Fuel,
            rate,
            [0.0; 3],
            -cool_power.abs().min(MAX_HEAT_POWER),
        )
    }

    /// Directional one-shot pre-detonator spark: fires briefly after start/reset to launch a
    /// unidirectional detonation wave along `dir` (with an inert trailing purge behind it),
    /// then goes dormant so subsequent laps self-sustain undisturbed.
    pub fn one_shot_igniter(pos: [f32; 2], dir: [f32; 2], r: f32, heat: f32) -> Self {
        Self::build(
            pos,
            dir,
            1.6,
            r,
            MatterKind::None,
            0.0,
            [0.0; 3],
            heat.abs().min(MAX_HEAT_POWER),
        )
        .with_one_shot(true)
    }

    /// Periodic pulsed igniter (e.g. auto-cycling Pulse Detonation Engine spark plug).
    pub fn pulsed_igniter(
        pos: [f32; 2],
        r: f32,
        heat: f32,
        freq: f32,
        duty: f32,
        phase_turns: f32,
    ) -> Self {
        Self::thermal(pos, r, heat.abs().min(MAX_HEAT_POWER)).with_pulse(freq, duty, phase_turns)
    }

    /// Coherent sinusoidal isentropic acoustic monopole source (zero DC drift, transparent superposition).
    pub fn acoustic_source(
        pos: [f32; 2],
        r: f32,
        amplitude: f32,
        freq: f32,
        phase_turns: f32,
    ) -> Self {
        Self::thermal(pos, r, amplitude.abs().min(MAX_HEAT_POWER)).with_acoustic(freq, phase_turns)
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
    pub fn mod_mode(self) -> EmitterModMode {
        EmitterModMode::from_u32(self.mod_ctrl[0].round().max(0.0) as u32)
    }
    pub fn is_one_shot(self) -> bool {
        self.mod_mode() == EmitterModMode::OneShot
    }
    pub fn is_pulsed(self) -> bool {
        self.mod_mode() == EmitterModMode::Pulse
    }
    pub fn is_acoustic(self) -> bool {
        self.mod_mode() == EmitterModMode::Acoustic
    }
    pub fn one_shot_start(self) -> f32 {
        self.mod_extra[0]
    }
    /// Stamps the trigger start time when the emitter is currently in One-Shot mode.
    pub fn arm_one_shot(&mut self, sim_time: f32) {
        if self.is_one_shot() {
            self.mod_extra[0] = sim_time.max(0.0);
        }
    }
    pub fn one_shot_elapsed(self, sim_time: f32) -> f32 {
        sim_time - self.mod_extra[0]
    }
    pub fn is_one_shot_active(self, sim_time: f32) -> bool {
        let elapsed = self.one_shot_elapsed(sim_time);
        self.is_one_shot() && (0.0..ONE_SHOT_IGNITE_WINDOW).contains(&elapsed)
    }
    pub fn is_one_shot_expired(self, sim_time: f32) -> bool {
        self.is_one_shot() && self.one_shot_elapsed(sim_time) >= ONE_SHOT_IGNITE_WINDOW
    }

    /// Keeps snapshot/project comparisons stable while a rainbow emitter's RGB changes each frame.
    pub fn stable_snapshot(self) -> Self {
        let mut clean = self;
        if clean.is_rainbow() {
            clean.color_rate[0] = 0.0;
            clean.color_rate[1] = 0.0;
            clean.color_rate[2] = 0.0;
        }
        clean
    }

    /// Acoustic modulation is Supersonic-only; Low-Mach normalizes affected emitters to steady output.
    pub fn normalize_for_solver_mode(&mut self, mode: SolverMode) {
        if mode == SolverMode::Incompressible && self.is_acoustic() {
            self.set_mod_mode(EmitterModMode::Continuous);
        }
    }
    pub fn mod_freq(self) -> f32 {
        normalize_mod_freq(self.mod_ctrl[1])
    }
    pub fn mod_phase_turns(self) -> f32 {
        self.mod_ctrl[2].rem_euclid(1.0)
    }
    pub fn mod_phase_deg(self) -> f32 {
        self.mod_phase_turns() * 360.0
    }
    pub fn mod_duty(self) -> f32 {
        normalize_mod_duty(self.mod_ctrl[3])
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
    pub fn set_mod_mode(&mut self, mode: EmitterModMode) {
        if !self.is_active() {
            return;
        }
        self.mod_ctrl[0] = mode as u32 as f32;
        if self.mod_ctrl[1] <= 1e-4 {
            self.mod_ctrl[1] = if mode == EmitterModMode::Acoustic {
                MOD_FREQ_ACOUSTIC_DEFAULT
            } else {
                MOD_FREQ_DEFAULT
            };
        }
        if self.mod_ctrl[3] <= 1e-4 {
            self.mod_ctrl[3] = MOD_DUTY_DEFAULT;
        }
    }
    pub fn set_mod_freq(&mut self, freq: f32) {
        self.mod_ctrl[1] = freq.clamp(MOD_FREQ_MIN, MAX_MOD_FREQ);
    }
    pub fn set_mod_phase_turns(&mut self, turns: f32) {
        self.mod_ctrl[2] = turns.rem_euclid(1.0);
    }
    pub fn set_mod_phase_deg(&mut self, deg: f32) {
        self.set_mod_phase_turns(deg / 360.0);
    }
    pub fn set_mod_duty(&mut self, duty: f32) {
        self.mod_ctrl[3] = duty.clamp(MOD_DUTY_MIN, MOD_DUTY_MAX);
    }
    pub fn set_one_shot(&mut self, on: bool) {
        self.set_mod_mode(if on {
            EmitterModMode::OneShot
        } else {
            EmitterModMode::Continuous
        });
    }
    pub fn with_one_shot(mut self, on: bool) -> Self {
        self.set_one_shot(on);
        self
    }
    pub fn with_pulse(mut self, freq: f32, duty: f32, phase_turns: f32) -> Self {
        self.set_mod_mode(EmitterModMode::Pulse);
        self.set_mod_freq(freq);
        self.set_mod_duty(duty);
        self.set_mod_phase_turns(phase_turns);
        self
    }
    pub fn with_acoustic(mut self, freq: f32, phase_turns: f32) -> Self {
        self.set_mod_mode(EmitterModMode::Acoustic);
        self.set_mod_freq(freq);
        self.set_mod_phase_turns(phase_turns);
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
        match self.mod_mode() {
            EmitterModMode::OneShot => return "Pre-Detonator".to_owned(),
            EmitterModMode::Acoustic
                if self.matter() == MatterKind::None && !self.is_directional() =>
            {
                return format!("Acoustic {:.1} Hz", self.mod_freq());
            }
            _ => {}
        }
        let mut parts = Vec::new();
        if self.is_pulsed() {
            parts.push("Pulsed");
        } else if self.is_acoustic() {
            parts.push("Wave");
        }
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
    pub sim_time: f32,
    pub one_shot_window: f32,
    pub _pad1: u32,
    pub _pad2: u32,
    pub emitters: [EmitterGpu; MAX_EMITTERS],
}

impl Default for EmitterUniform {
    fn default() -> Self {
        Self {
            vel_n: 512,
            tracer_n: 1024,
            dt: 1.0 / 120.0,
            count: 0,
            sim_time: 0.0,
            one_shot_window: ONE_SHOT_IGNITE_WINDOW,
            _pad1: 0,
            _pad2: 0,
            emitters: [EmitterGpu::none(); MAX_EMITTERS],
        }
    }
}

impl EmitterUniform {
    pub fn from_emitters(vel_n: u32, tracer_n: u32, dt: f32, emitters: &[EmitterGpu]) -> Self {
        Self::from_emitters_at(vel_n, tracer_n, dt, 0.0, emitters)
    }

    pub fn from_emitters_at(
        vel_n: u32,
        tracer_n: u32,
        dt: f32,
        sim_time: f32,
        emitters: &[EmitterGpu],
    ) -> Self {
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
            sim_time,
            one_shot_window: ONE_SHOT_IGNITE_WINDOW,
            _pad1: 0,
            _pad2: 0,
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
