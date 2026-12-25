use bytemuck::{Pod, Zeroable};

use crate::gpu::buffers::{PingPongBuffer, create_zeroed_storage_buffer};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridDims {
    pub vel_n: u32,
    pub tracer_n: u32,
}

impl GridDims {
    pub const fn new(vel_n: u32, tracer_n: u32) -> Self {
        Self { vel_n, tracer_n }
    }

    pub const fn vel_cells(self) -> usize {
        (self.vel_n as usize) * (self.vel_n as usize)
    }

    pub const fn u_faces(self) -> usize {
        ((self.vel_n + 1) as usize) * (self.vel_n as usize)
    }

    pub const fn v_faces(self) -> usize {
        (self.vel_n as usize) * ((self.vel_n + 1) as usize)
    }

    pub const fn tracer_cells(self) -> usize {
        (self.tracer_n as usize) * (self.tracer_n as usize)
    }

    pub fn dx(self) -> f32 {
        1.0 / self.vel_n as f32
    }
}

/// Maximum dimensionless temperature perturbation (+280 -> 20 + 280*5 = 1420 °C adiabatic flame cap).
pub const TEMP_MAX: f32 = 280.0;
pub const FUEL_MAX: f32 = 1.5;
pub const BURN_EXPANSION: f32 = 2.0;
pub const FULL_SOLID: f32 = 0.98;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SimParamsUniform {
    pub vel_n: u32,
    pub tracer_n: u32,
    pub dt: f32,
    pub dx: f32,
    pub vorticity_eps: f32,
    pub buoyancy: f32,
    pub temp_relax: f32,
    pub temp_max: f32,
    pub vel_blocks: u32,
    pub tracer_blocks: u32,
    pub viscosity: f32,
    pub fuel_max: f32,
    pub burn_expansion: f32,
    pub full_solid: f32,
    pub probe_uv: [f32; 2],
    pub thermal_diff: f32,
    pub fuel_diff: f32,
    pub solver_mode: u32,
    pub diff_substeps: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SourceUniform {
    pub pos_uv: [f32; 2],
    pub prev_uv: [f32; 2],
    pub delta_uv: [f32; 2],
    pub radius_uv: f32,
    pub strength: f32,
    pub color_oklab: [f32; 3],
    pub mode: u32, // 0=none, 1=tracer_add, 2=tracer_erase, 3=stir, 4=heat, 5=cool, 6=vel_damp, 7=fuel_add, 8=ignite
    pub dt: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

impl Default for SourceUniform {
    fn default() -> Self {
        Self {
            pos_uv: [-1.0, -1.0],
            prev_uv: [-1.0, -1.0],
            delta_uv: [0.0, 0.0],
            radius_uv: 0.03,
            strength: 0.0,
            color_oklab: [0.85, -0.11, 0.02],
            mode: 0,
            dt: 1.0 / 120.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
pub struct SimStats {
    /// Low-Mach: max cell speed; Compressible: max Mach number.
    pub max_speed: f32,
    /// Peak pressure magnitude `max(|pressure_min|, |pressure_max|)` used for color norms.
    pub max_pressure: f32,
    pub mean_p: f32,
    /// Low-Mach: max `|curl u|`; Compressible: max `|∇ρ|` (sim).
    pub max_vort: f32,
    pub min_temp: f32,
    pub max_temp: f32,
    pub max_smoke: f32,
    pub probe_valid: f32,
    pub probe_u: f32,
    pub probe_v: f32,
    pub probe_p: f32,
    pub probe_vort: f32,
    pub probe_temp: f32,
    pub probe_aux1: f32,
    pub probe_aux2: f32,
    pub probe_solid: f32,
    pub euler_rho_clamps: f32,
    pub euler_pressure_clamps: f32,
    pub euler_velocity_clamps: f32,
    /// Max cell speed magnitude independent of Mach (used by PIV/LIC and flow diagnostics).
    pub max_velocity: f32,
    pub pressure_min: f32,
    pub pressure_max: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct VelPartialBlock {
    pub max_speed: f32,
    pub min_p: f32,
    pub max_p: f32,
    pub sum_p: f32,
    pub max_vort: f32,
    pub min_temp: f32,
    pub max_temp: f32,
    pub fluid_count: f32,
    pub max_velocity: f32,
}

pub const REDUCE_WG_SIZE: u32 = 256;

pub struct FluidBuffers {
    pub dims: GridDims,
    pub u: PingPongBuffer,
    pub v: PingPongBuffer,
    pub u_back: wgpu::Buffer,
    pub v_back: wgpu::Buffer,
    pub p: wgpu::Buffer,
    pub div: wgpu::Buffer,
    pub omega: wgpu::Buffer,
    pub temperature: PingPongBuffer,
    pub temp_hat: wgpu::Buffer,
    pub temp_back: wgpu::Buffer,
    pub solid_fraction: wgpu::Buffer,
    pub tracer: PingPongBuffer,
    pub tracer_hat: wgpu::Buffer,
    pub tracer_back: wgpu::Buffer,
    pub tracer_f16: PingPongBuffer,
    pub tracer_f16_hat: wgpu::Buffer,
    pub tracer_f16_back: wgpu::Buffer,
    pub vel_partials: wgpu::Buffer,
    pub tracer_partials: wgpu::Buffer,
    pub stats: wgpu::Buffer,
    pub vel_blocks: u32,
    pub tracer_blocks: u32,
}

impl FluidBuffers {
    pub fn new(device: &wgpu::Device, dims: GridDims) -> Self {
        let f32_bytes = std::mem::size_of::<f32>() as u64;
        let vec4_bytes = std::mem::size_of::<[f32; 4]>() as u64;

        let u_bytes = dims.u_faces() as u64 * f32_bytes;
        let v_bytes = dims.v_faces() as u64 * f32_bytes;
        let cell_bytes = dims.vel_cells() as u64 * f32_bytes;
        let thermal_bytes = dims.vel_cells() as u64 * vec4_bytes;
        let tracer_bytes = dims.tracer_cells() as u64 * vec4_bytes;
        let tracer_f16_bytes = if device.features().contains(wgpu::Features::SHADER_F16) {
            dims.tracer_cells() as u64 * 8
        } else {
            8
        };

        let vel_blocks = (dims.vel_cells() as u32).div_ceil(REDUCE_WG_SIZE);
        let tracer_blocks = (dims.tracer_cells() as u32).div_ceil(REDUCE_WG_SIZE);

        let empty = wgpu::BufferUsages::empty();

        Self {
            dims,
            u: PingPongBuffer::new(device, "mac-u", u_bytes, empty),
            v: PingPongBuffer::new(device, "mac-v", v_bytes, empty),
            u_back: create_zeroed_storage_buffer(device, "mac-u-back", u_bytes, empty),
            v_back: create_zeroed_storage_buffer(device, "mac-v-back", v_bytes, empty),
            p: create_zeroed_storage_buffer(device, "pressure", cell_bytes, empty),
            div: create_zeroed_storage_buffer(device, "divergence", cell_bytes, empty),
            omega: create_zeroed_storage_buffer(device, "vorticity", cell_bytes, empty),
            temperature: PingPongBuffer::new(device, "temperature", thermal_bytes, empty),
            temp_hat: create_zeroed_storage_buffer(device, "temp-hat", thermal_bytes, empty),
            temp_back: create_zeroed_storage_buffer(device, "temp-back", thermal_bytes, empty),
            solid_fraction: create_zeroed_storage_buffer(
                device,
                "solid-fraction",
                cell_bytes,
                empty,
            ),
            tracer: PingPongBuffer::new(device, "tracer-oklab", tracer_bytes, empty),
            tracer_hat: create_zeroed_storage_buffer(device, "tracer-hat", tracer_bytes, empty),
            tracer_back: create_zeroed_storage_buffer(device, "tracer-back", tracer_bytes, empty),
            tracer_f16: PingPongBuffer::new(device, "tracer-oklab-f16", tracer_f16_bytes, empty),
            tracer_f16_hat: create_zeroed_storage_buffer(
                device,
                "tracer-hat-f16",
                tracer_f16_bytes,
                empty,
            ),
            tracer_f16_back: create_zeroed_storage_buffer(
                device,
                "tracer-back-f16",
                tracer_f16_bytes,
                empty,
            ),
            vel_partials: create_zeroed_storage_buffer(
                device,
                "vel-reduce-partials",
                u64::from(vel_blocks + 1) * std::mem::size_of::<VelPartialBlock>() as u64,
                empty,
            ),
            tracer_partials: create_zeroed_storage_buffer(
                device,
                "tracer-reduce-partials",
                u64::from(tracer_blocks) * f32_bytes,
                empty,
            ),
            stats: create_zeroed_storage_buffer(
                device,
                "sim-stats",
                std::mem::size_of::<SimStats>() as u64,
                empty,
            ),
            vel_blocks,
            tracer_blocks,
        }
    }

    pub fn clear_all(&self, encoder: &mut wgpu::CommandEncoder) {
        self.u.clear(encoder);
        self.v.clear(encoder);
        encoder.clear_buffer(&self.u_back, 0, None);
        encoder.clear_buffer(&self.v_back, 0, None);
        encoder.clear_buffer(&self.p, 0, None);
        encoder.clear_buffer(&self.div, 0, None);
        encoder.clear_buffer(&self.omega, 0, None);
        self.temperature.clear(encoder);
        encoder.clear_buffer(&self.temp_hat, 0, None);
        encoder.clear_buffer(&self.temp_back, 0, None);
        encoder.clear_buffer(&self.solid_fraction, 0, None);
        self.clear_tracer(encoder);
        encoder.clear_buffer(&self.stats, 0, None);
    }

    pub fn clear_tracer(&self, encoder: &mut wgpu::CommandEncoder) {
        self.tracer.clear(encoder);
        encoder.clear_buffer(&self.tracer_hat, 0, None);
        encoder.clear_buffer(&self.tracer_back, 0, None);
        self.tracer_f16.clear(encoder);
        encoder.clear_buffer(&self.tracer_f16_hat, 0, None);
        encoder.clear_buffer(&self.tracer_f16_back, 0, None);
    }

    pub fn clear_flow(&self, encoder: &mut wgpu::CommandEncoder) {
        self.u.clear(encoder);
        self.v.clear(encoder);
        encoder.clear_buffer(&self.u_back, 0, None);
        encoder.clear_buffer(&self.v_back, 0, None);
        encoder.clear_buffer(&self.p, 0, None);
        encoder.clear_buffer(&self.div, 0, None);
        encoder.clear_buffer(&self.omega, 0, None);
    }

    pub fn clear_temperature(&self, encoder: &mut wgpu::CommandEncoder) {
        self.temperature.clear(encoder);
        encoder.clear_buffer(&self.temp_hat, 0, None);
        encoder.clear_buffer(&self.temp_back, 0, None);
    }

    pub fn clear_solids(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.solid_fraction, 0, None);
    }
}

/// Converts sRGB [0, 1]^3 into Björn Ottosson's OKLab (L, a, b).
pub fn srgb_to_oklab(srgb: [f32; 3]) -> [f32; 3] {
    fn to_linear(c: f32) -> f32 {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    }
    let r = to_linear(srgb[0].clamp(0.0, 1.0));
    let g = to_linear(srgb[1].clamp(0.0, 1.0));
    let b = to_linear(srgb[2].clamp(0.0, 1.0));

    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();

    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

/// Converts OKLab (L, a, b) back to clamped sRGB [0, 1]^3.
pub fn oklab_to_srgb(lab: [f32; 3]) -> [f32; 3] {
    fn to_srgb(c: f32) -> f32 {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.003_130_8 {
            12.92 * c
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    }
    let (l_k, a, b) = (lab[0], lab[1], lab[2]);
    let l = (l_k + 0.396_337_78 * a + 0.215_803_76 * b).powi(3);
    let m = (l_k - 0.105_561_35 * a - 0.063_854_17 * b).powi(3);
    let s = (l_k - 0.089_484_18 * a - 1.291_485_5 * b).powi(3);
    let r = 4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s;
    let g = -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s;
    let bl = -0.004_196_086 * l - 0.703_418_6 * m + 1.707_614_7 * s;
    [to_srgb(r), to_srgb(g), to_srgb(bl)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_and_stats_layouts_match_wgsl() {
        assert_eq!(std::mem::size_of::<SimParamsUniform>(), 80);
        assert_eq!(std::mem::offset_of!(SimParamsUniform, viscosity), 40);
        assert_eq!(std::mem::offset_of!(SimParamsUniform, fuel_max), 44);
        assert_eq!(std::mem::offset_of!(SimParamsUniform, burn_expansion), 48);
        assert_eq!(std::mem::offset_of!(SimParamsUniform, full_solid), 52);
        assert_eq!(std::mem::offset_of!(SimParamsUniform, probe_uv), 56);
        assert_eq!(std::mem::offset_of!(SimParamsUniform, thermal_diff), 64);
        assert_eq!(std::mem::offset_of!(SimParamsUniform, solver_mode), 72);
        assert_eq!(std::mem::offset_of!(SimParamsUniform, diff_substeps), 76);
        assert_eq!(std::mem::size_of::<SourceUniform>(), 64);
        assert_eq!(std::mem::offset_of!(SourceUniform, color_oklab), 32);
        assert_eq!(std::mem::offset_of!(SourceUniform, mode), 44);
        assert_eq!(std::mem::offset_of!(SourceUniform, dt), 48);
        assert_eq!(std::mem::size_of::<SimStats>(), 88);
        assert_eq!(std::mem::size_of::<VelPartialBlock>(), 36);
    }

    #[test]
    fn srgb_to_oklab_preserves_signed_chroma_and_neutral_white() {
        let white = srgb_to_oklab([1.0, 1.0, 1.0]);
        assert!((white[0] - 1.0).abs() < 1e-4);
        assert!(white[1].abs() < 1e-4 && white[2].abs() < 1e-4);

        // Cyan has negative OKLab `a` channel (green-cyan side)
        let cyan = srgb_to_oklab([98.0 / 255.0, 234.0 / 255.0, 211.0 / 255.0]);
        assert!(
            cyan[1] < -0.05,
            "cyan OKLab a should be negative, got {}",
            cyan[1]
        );
        // Rose has positive OKLab `a` channel (red-magenta side)
        let rose = srgb_to_oklab([251.0 / 255.0, 113.0 / 255.0, 133.0 / 255.0]);
        assert!(
            rose[1] > 0.05,
            "rose OKLab a should be positive, got {}",
            rose[1]
        );
        // Roundtrip sRGB -> OKLab -> sRGB stays accurate within 1/255
        let back = oklab_to_srgb(rose);
        assert!((back[0] - 251.0 / 255.0).abs() < 0.01);
        assert!((back[1] - 113.0 / 255.0).abs() < 0.01);
        assert!((back[2] - 133.0 / 255.0).abs() < 0.01);
    }
}
