use crate::config::SimConfig;
use crate::fluid::GpuFluid;
use crate::fluid::boundary::BoundaryConfig;
use crate::fluid::emitter::{EmitterGpu, EmitterKind};
use crate::fluid::fields::srgb_to_oklab;
use crate::fluid::solid::ShapeGpu;
use crate::tool::TRACER_SWATCHES;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresetId {
    FreeChamber,
    KarmanVortex,
    ThermalPlume,
    VenturiJet,
    TwinJets,
    TubeBank,
}

impl PresetId {
    pub const ALL: [Self; 6] = [
        Self::FreeChamber,
        Self::KarmanVortex,
        Self::ThermalPlume,
        Self::VenturiJet,
        Self::TwinJets,
        Self::TubeBank,
    ];

    pub const fn title(self) -> &'static str {
        match self {
            Self::FreeChamber => "Free Chamber",
            Self::KarmanVortex => "Kármán Vortex",
            Self::ThermalPlume => "Thermal Plume",
            Self::VenturiJet => "Venturi Jet",
            Self::TwinJets => "Twin Colliding Jets",
            Self::TubeBank => "Tube Bank",
        }
    }

    pub const fn subtitle(self) -> &'static str {
        match self {
            Self::FreeChamber => "Closed walls · clean canvas",
            Self::KarmanVortex => "Wind tunnel · cylinder wake & 3-color smoke rake",
            Self::ThermalPlume => "Open top · buoyant hot column & side entrainment",
            Self::VenturiJet => "Converging throat · Bernoulli speed-up & low-p core",
            Self::TwinJets => "Closed cavity · opposing fans & shear roll-up",
            Self::TubeBank => "Wind tunnel · staggered 5-cylinder wake interference",
        }
    }

    pub fn build(self) -> PresetScene {
        let swatch = |idx: usize| srgb_to_oklab(TRACER_SWATCHES[idx].rgb_f32());
        let nozzle = |x: f32, y: f32, r: f32, s: f32, sw: usize| {
            EmitterGpu::new(EmitterKind::Nozzle, [x, y], [0.0, 0.0], r, s, swatch(sw))
        };

        match self {
            Self::FreeChamber => PresetScene {
                boundary: BoundaryConfig::closed(),
                shapes: Vec::new(),
                emitters: Vec::new(),
                buoyancy: 0.85,
                vorticity: 0.35,
                temp_relax: 0.05,
            },
            Self::KarmanVortex => PresetScene {
                boundary: BoundaryConfig::wind_tunnel(0.95),
                // Slight vertical offset breaks numerical symmetry quickly for crisp vortex shedding.
                shapes: vec![ShapeGpu::circle(0.28, 0.493, 0.068)],
                emitters: vec![
                    nozzle(0.11, 0.44, 0.016, 0.72, 0),
                    nozzle(0.11, 0.50, 0.016, 0.72, 1),
                    nozzle(0.11, 0.56, 0.016, 0.72, 2),
                ],
                buoyancy: 0.85,
                vorticity: 0.55,
                temp_relax: 0.05,
            },
            Self::ThermalPlume => PresetScene {
                boundary: BoundaryConfig::open_top(),
                shapes: Vec::new(),
                emitters: vec![
                    EmitterGpu::new(
                        EmitterKind::Heat,
                        [0.50, 0.86],
                        [0.0, 0.0],
                        0.048,
                        0.90,
                        [0.0; 3],
                    ),
                    nozzle(0.50, 0.84, 0.026, 0.72, 1),
                    nozzle(0.36, 0.82, 0.015, 0.50, 0),
                    nozzle(0.64, 0.82, 0.015, 0.50, 2),
                ],
                buoyancy: 1.25,
                vorticity: 0.45,
                temp_relax: 0.04,
            },
            Self::VenturiJet => PresetScene {
                boundary: BoundaryConfig::wind_tunnel(0.75),
                shapes: vec![
                    ShapeGpu::rect_from_corners([0.30, 0.0], [0.46, 0.36]),
                    ShapeGpu::rect_from_corners([0.30, 0.64], [0.46, 1.0]),
                ],
                emitters: vec![
                    nozzle(0.10, 0.40, 0.018, 0.70, 0),
                    nozzle(0.10, 0.50, 0.018, 0.70, 4),
                    nozzle(0.10, 0.60, 0.018, 0.70, 3),
                ],
                buoyancy: 0.85,
                vorticity: 0.40,
                temp_relax: 0.05,
            },
            Self::TwinJets => PresetScene {
                boundary: BoundaryConfig::closed(),
                shapes: Vec::new(),
                emitters: vec![
                    EmitterGpu::new(
                        EmitterKind::Fan,
                        [0.14, 0.46],
                        [0.98, 0.18],
                        0.042,
                        0.90,
                        [0.0; 3],
                    ),
                    EmitterGpu::new(
                        EmitterKind::Nozzle,
                        [0.20, 0.47],
                        [0.98, 0.18],
                        0.022,
                        0.75,
                        swatch(0),
                    ),
                    EmitterGpu::new(
                        EmitterKind::Fan,
                        [0.86, 0.54],
                        [-0.98, -0.18],
                        0.042,
                        0.90,
                        [0.0; 3],
                    ),
                    EmitterGpu::new(
                        EmitterKind::Nozzle,
                        [0.80, 0.53],
                        [-0.98, -0.18],
                        0.022,
                        0.75,
                        swatch(2),
                    ),
                ],
                buoyancy: 0.85,
                vorticity: 0.50,
                temp_relax: 0.05,
            },
            Self::TubeBank => PresetScene {
                boundary: BoundaryConfig::wind_tunnel(0.90),
                shapes: vec![
                    ShapeGpu::circle(0.30, 0.34, 0.055),
                    ShapeGpu::circle(0.30, 0.66, 0.055),
                    ShapeGpu::circle(0.52, 0.22, 0.055),
                    ShapeGpu::circle(0.52, 0.50, 0.055),
                    ShapeGpu::circle(0.52, 0.78, 0.055),
                ],
                emitters: vec![
                    nozzle(0.10, 0.26, 0.015, 0.68, 0),
                    nozzle(0.10, 0.42, 0.015, 0.68, 1),
                    nozzle(0.10, 0.58, 0.015, 0.68, 2),
                    nozzle(0.10, 0.74, 0.015, 0.68, 3),
                ],
                buoyancy: 0.85,
                vorticity: 0.45,
                temp_relax: 0.05,
            },
        }
    }
}

pub struct PresetScene {
    pub boundary: BoundaryConfig,
    pub shapes: Vec<ShapeGpu>,
    pub emitters: Vec<EmitterGpu>,
    pub buoyancy: f32,
    pub vorticity: f32,
    pub temp_relax: f32,
}

impl PresetScene {
    pub fn apply(
        self,
        sim: &mut SimConfig,
        fluid: &mut GpuFluid,
        shapes: &mut Vec<ShapeGpu>,
        emitters: &mut Vec<EmitterGpu>,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        sim.boundary = self.boundary;
        sim.buoyancy = self.buoyancy;
        sim.vorticity = self.vorticity;
        sim.temp_relax = self.temp_relax;
        sim.paused = false;

        *shapes = self.shapes;
        *emitters = self.emitters;
        fluid.boundary = sim.boundary.clone();
        fluid.reset(encoder);
        fluid.schedule_stats_copy(encoder);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fluid::emitter::MAX_EMITTERS;
    use crate::fluid::solid::MAX_SOLID_SHAPES;

    #[test]
    fn all_presets_are_valid_and_within_gpu_limits() {
        for id in PresetId::ALL {
            let scene = id.build();
            assert!(
                scene.shapes.len() <= MAX_SOLID_SHAPES,
                "{:?} exceeds MAX_SOLID_SHAPES",
                id
            );
            assert!(
                scene.emitters.len() <= MAX_EMITTERS,
                "{:?} exceeds MAX_EMITTERS",
                id
            );
            assert!(
                !scene.boundary.inflow_blocked_by_no_outflow(),
                "{:?} must not have blocked inflow without outflow",
                id
            );
        }
    }

    #[test]
    fn all_presets_step_cleanly_on_gpu() {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("headless GPU adapter must be available");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gaslab-preset-test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .expect("headless GPU device creation failed");

        let dims = crate::fluid::fields::GridDims::new(64, 64);
        let mut fluid = GpuFluid::new(&device, dims);
        let mut sim = SimConfig::default();
        let mut shapes = Vec::new();
        let mut emitters = Vec::new();

        for id in PresetId::ALL {
            let mut enc = device.create_command_encoder(&Default::default());
            id.build()
                .apply(&mut sim, &mut fluid, &mut shapes, &mut emitters, &mut enc);
            queue.submit(std::iter::once(enc.finish()));

            fluid.write_solid_uniform(&queue, crate::config::FIXED_DT, 0.02, &shapes, None);
            fluid.write_emitter_uniform(&queue, crate::config::FIXED_DT, &emitters);
            fluid.write_step_uniforms(
                &queue,
                crate::config::FIXED_DT,
                sim.vorticity,
                sim.buoyancy,
                sim.temp_relax,
                crate::fluid::fields::SourceUniform::default(),
            );

            let mut enc = device.create_command_encoder(&Default::default());
            for _ in 0..20 {
                fluid.encode_step(&mut enc, sim.vorticity, sim.buoyancy, false);
            }
            fluid.schedule_stats_copy(&mut enc);
            queue.submit(std::iter::once(enc.finish()));
            fluid.begin_stats_map();
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            fluid.poll_stats(&device);
            let st = fluid.cached_stats();
            assert!(
                st.max_speed.is_finite()
                    && st.max_pressure.is_finite()
                    && st.max_vort.is_finite()
                    && st.max_smoke.is_finite(),
                "non-finite stats in preset {:?}: {:?}",
                id,
                st
            );
            if id != PresetId::FreeChamber {
                assert!(
                    st.max_speed > 0.05 && st.max_smoke > 0.1,
                    "active preset {:?} should drive flow & smoke: {:?}",
                    id,
                    st
                );
            }
        }
    }
}
