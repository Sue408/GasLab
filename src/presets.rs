use crate::config::{SimConfig, SolverMode, ViewKind};
use crate::fluid::GpuFluid;
use crate::fluid::boundary::BoundaryConfig;
use crate::fluid::emitter::{EmitterGpu, MatterKind};
use crate::fluid::fields::srgb_to_oklab;
use crate::fluid::solid::{ShapeGpu, SolidMotion};
use crate::project::{PROJECT_SCHEMA_VERSION, ProjectRecipe};
use crate::scene::SceneObjects;
use crate::tool::TRACER_SWATCHES;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresetId {
    FreeChamber,
    KarmanVortex,
    ThermalPlume,
    BunsenBurner,
    Afterburner,
    VenturiJet,
    TwinJets,
    TubeBank,
    AutorotatingRotor,
    VortexRingCannon,
    DeLavalNozzle,
    RocketEngine,
    PulseDetonation,
    RotatingDetonation,
    ScramjetCombustor,
    SupersonicWedge,
    SupersonicAirfoil,
    AcousticDoubleSlit,
    AcousticPhasedArray,
}

impl PresetId {
    pub const ALL: [Self; 19] = [
        Self::FreeChamber,
        Self::KarmanVortex,
        Self::ThermalPlume,
        Self::BunsenBurner,
        Self::Afterburner,
        Self::VenturiJet,
        Self::TwinJets,
        Self::TubeBank,
        Self::AutorotatingRotor,
        Self::VortexRingCannon,
        Self::DeLavalNozzle,
        Self::RocketEngine,
        Self::PulseDetonation,
        Self::RotatingDetonation,
        Self::ScramjetCombustor,
        Self::SupersonicWedge,
        Self::SupersonicAirfoil,
        Self::AcousticDoubleSlit,
        Self::AcousticPhasedArray,
    ];

    pub const fn is_supersonic(self) -> bool {
        matches!(
            self,
            Self::DeLavalNozzle
                | Self::RocketEngine
                | Self::PulseDetonation
                | Self::RotatingDetonation
                | Self::ScramjetCombustor
                | Self::SupersonicWedge
                | Self::SupersonicAirfoil
                | Self::AcousticDoubleSlit
                | Self::AcousticPhasedArray
        )
    }

    pub const fn prefers_dark_chamber(self) -> bool {
        matches!(
            self,
            Self::BunsenBurner
                | Self::Afterburner
                | Self::VortexRingCannon
                | Self::RocketEngine
                | Self::PulseDetonation
                | Self::RotatingDetonation
                | Self::ScramjetCombustor
        )
    }

    pub const fn default_view(self) -> ViewKind {
        match self {
            Self::DeLavalNozzle => ViewKind::Velocity,
            Self::SupersonicWedge => ViewKind::Vorticity,
            Self::SupersonicAirfoil => ViewKind::Velocity,
            Self::AcousticDoubleSlit | Self::AcousticPhasedArray => ViewKind::Pressure,
            _ => ViewKind::Tracer,
        }
    }

    pub const fn domain_length_m(self) -> f32 {
        match self {
            Self::BunsenBurner => 0.4,
            _ => 1.0,
        }
    }

    pub const fn experiment_note(self) -> &'static str {
        match self {
            Self::FreeChamber => {
                "Drag Smoke (1), Stir (2), or Heat (3) directly on the chamber, or open Projects (P) to load an experiment."
            }
            Self::KarmanVortex => {
                "Drag the cylinder up/down with Obstacle (4) or change wind speed in Vent (5) to watch vortex shedding frequency shift."
            }
            Self::ThermalPlume => {
                "Hot gas expands and rises by buoyancy, pulling ambient air inward from both sides. Try swapping to the Temperature lens."
            }
            Self::BunsenBurner => {
                "Pre-mixed fuel ignites above the twin baffles into an HDR flame. Toggle Paper/Darkroom top-right to compare optics."
            }
            Self::Afterburner => {
                "The circular flameholder stabilizes combustion in a high-speed converging duct. Inspect Pressure and Temperature lenses."
            }
            Self::VenturiJet => {
                "Flow accelerates through the narrow throat while static pressure drops — check the Pressure lens to verify Bernoulli's principle."
            }
            Self::TwinJets => {
                "Two slightly offset opposing jets shear against each other and roll into alternating vortices inside a closed cavity."
            }
            Self::TubeBank => {
                "Staggered cylinders create coupled wake interference. Swap to Vorticity to see alternating positive/negative eddies."
            }
            Self::AutorotatingRotor => {
                "A lower flow deflector drives asymmetric pressure across the Pinned turbine blade, spinning it continuously and shedding rotating vortex streets. Select (4) to tune density or switch to Free."
            }
            Self::VortexRingCannon => {
                "A pulsed rainbow nozzle fires crisp periodic vortex rings through twin nozzle lips. Select the emitter (6) to tune Pulse frequency & duty cycle, or drop an obstacle into the ring path."
            }
            Self::DeLavalNozzle => {
                "Pressurized plenum chokes the throat to Ma = 1.0 (sharp contour line) and expands into supersonic shock diamonds."
            }
            Self::RocketEngine => {
                "Reactive combustion heats and pressurizes the chamber, driving glowing Mach shock diamonds out the bell nozzle. Select Left Vent (5) to throttle."
            }
            Self::PulseDetonation => {
                "Auto-cycling Pulse Detonation Engine: check-valve injectors refill the barrel between periodic spark pulses, launching repeating Mach 3+ muzzle blasts."
            }
            Self::RotatingDetonation => {
                "Sixteen check-valve cold fuel injectors ring the centerbody as a single Mach 3.5+ detonation wave orbits continuously, trailing a spiral oblique shock into the absorbing far-field. Drop a Pinned airfoil (4) outside to harvest its swirl."
            }
            Self::ScramjetCombustor => {
                "Mach 2.1 freestream compresses through oblique inlet shocks, igniting fuel behind the central wedge strut in supersonic flow."
            }
            Self::SupersonicWedge => {
                "Mach 2.0 flow strikes the symmetric wedge, creating crisp attached oblique shocks and trailing expansion fans in Schlieren."
            }
            Self::SupersonicAirfoil => {
                "Mach 1.65 flow hits an 8° NACA airfoil. Select the airfoil (4) and adjust Angle to watch the bow shock tilt live."
            }
            Self::AcousticDoubleSlit => {
                "A coherent acoustic monopole diffracts through twin narrow slits into an absorbing far-field, forming textbook Young's constructive & destructive interference fringes. Compare Pressure and Schlieren lenses."
            }
            Self::AcousticPhasedArray => {
                "Six coherent acoustic elements with progressive phase lag steer a focused sound beam diagonally upward without moving parts. Select elements (6) to adjust Phase or Frequency."
            }
        }
    }

    pub fn to_recipe(self) -> ProjectRecipe {
        let s = self.build();
        ProjectRecipe {
            schema_version: PROJECT_SCHEMA_VERSION,
            title: self.title().to_owned(),
            subtitle: self.subtitle().to_owned(),
            experiment_note: self.experiment_note().to_owned(),
            solver_mode: s.solver_mode,
            domain_length_m: self.domain_length_m(),
            default_view: self.default_view(),
            prefers_dark_chamber: self.prefers_dark_chamber(),
            buoyancy: s.buoyancy,
            vorticity: s.vorticity,
            temp_relax: s.temp_relax,
            viscosity: 0.0,
            boundary: s.boundary,
            shapes: s.shapes,
            emitters: s.emitters,
        }
    }

    pub const fn title(self) -> &'static str {
        match self {
            Self::FreeChamber => "Free Chamber",
            Self::KarmanVortex => "Kármán Vortex",
            Self::ThermalPlume => "Thermal Plume",
            Self::BunsenBurner => "Bunsen Burner",
            Self::Afterburner => "Afterburner",
            Self::VenturiJet => "Venturi Jet",
            Self::TwinJets => "Twin Colliding Jets",
            Self::TubeBank => "Tube Bank",
            Self::AutorotatingRotor => "Wind Rotor",
            Self::VortexRingCannon => "Vortex Ring Cannon",
            Self::DeLavalNozzle => "de Laval Nozzle",
            Self::RocketEngine => "Rocket Exhaust",
            Self::PulseDetonation => "Pulse Detonation",
            Self::RotatingDetonation => "Rotating Detonation",
            Self::ScramjetCombustor => "Scramjet Duct",
            Self::SupersonicWedge => "Supersonic Wedge",
            Self::SupersonicAirfoil => "Transonic Airfoil",
            Self::AcousticDoubleSlit => "Acoustic Double-Slit",
            Self::AcousticPhasedArray => "Phased Array",
        }
    }

    pub const fn subtitle(self) -> &'static str {
        match self {
            Self::FreeChamber => "Closed walls · clean canvas",
            Self::KarmanVortex => "Wind tunnel · cylinder wake & 3-color smoke rake",
            Self::ThermalPlume => "Open top · buoyant hot column & side entrainment",
            Self::BunsenBurner => "Open bench · ignited fuel jet with HDR flame & soot",
            Self::Afterburner => "Converging throat · flameholder & roaring exhaust",
            Self::VenturiJet => "Converging throat · Bernoulli speed-up & low-p core",
            Self::TwinJets => "Closed cavity · opposing fans & shear roll-up",
            Self::TubeBank => "Wind tunnel · staggered 5-cylinder wake interference",
            Self::AutorotatingRotor => "Two-way FSI · pinned turbine blade & vortex shedding",
            Self::VortexRingCannon => "Pulsed rainbow jet · periodic smoke vortex rings",
            Self::DeLavalNozzle => "Euler · choked throat, Mach > 1.5 & shock diamonds",
            Self::RocketEngine => "Reactive Euler · glowing Mach-diamond bell exhaust",
            Self::PulseDetonation => "Reactive Euler · auto-cycling PDE & muzzle shock train",
            Self::RotatingDetonation => "Reactive Euler · annular Ma 3.5+ spinning RDE wave",
            Self::ScramjetCombustor => "Reactive Euler · Ma 2.1 oblique shock-train combustor",
            Self::SupersonicWedge => "Euler · Mach 2.0 oblique shock & expansion fan",
            Self::SupersonicAirfoil => "Euler · Mach 1.65 bow shock on 8° NACA airfoil",
            Self::AcousticDoubleSlit => {
                "Acoustics · coherent diffraction & Young interference fringes"
            }
            Self::AcousticPhasedArray => "Acoustics · 6-element phase-steered sound beam",
        }
    }

    pub fn build(self) -> PresetScene {
        let swatch = |idx: usize| srgb_to_oklab(TRACER_SWATCHES[idx].rgb_f32());
        let smoke =
            |x: f32, y: f32, r: f32, s: f32, sw: usize| EmitterGpu::smoke([x, y], r, s, swatch(sw));
        let solver_mode = if self.is_supersonic() {
            SolverMode::Compressible
        } else {
            SolverMode::Incompressible
        };
        let mut s = match self {
            Self::FreeChamber => PresetScene::new(
                BoundaryConfig::closed(),
                Vec::new(),
                Vec::new(),
                1.70,
                0.35,
                0.05,
            ),
            Self::KarmanVortex => PresetScene::new(
                BoundaryConfig::wind_tunnel(0.95),
                vec![ShapeGpu::circle(0.28, 0.493, 0.068)],
                vec![
                    smoke(0.11, 0.44, 0.016, 0.80, 0),
                    smoke(0.11, 0.50, 0.016, 0.80, 1),
                    smoke(0.11, 0.56, 0.016, 0.80, 2),
                ],
                1.70,
                0.55,
                0.05,
            ),
            Self::ThermalPlume => PresetScene::new(
                BoundaryConfig::open_top(),
                Vec::new(),
                vec![
                    EmitterGpu::build(
                        [0.50, 0.85],
                        [0.0, 0.0],
                        0.0,
                        0.044,
                        MatterKind::Smoke,
                        0.85,
                        swatch(1),
                        0.90,
                    ),
                    smoke(0.36, 0.82, 0.015, 0.60, 0),
                    smoke(0.64, 0.82, 0.015, 0.60, 2),
                ],
                2.50,
                0.38,
                0.04,
            ),
            Self::BunsenBurner => PresetScene::new(
                BoundaryConfig::open_lab_bench(),
                vec![
                    ShapeGpu::capsule([0.432, 0.82], [0.432, 0.945], 0.014),
                    ShapeGpu::capsule([0.568, 0.82], [0.568, 0.945], 0.014),
                ],
                vec![
                    EmitterGpu::fuel_jet([0.50, 0.86], [0.0, -1.0], 0.60, 0.028, 1.25),
                    EmitterGpu::thermal([0.50, 0.785], 0.025, 1.38),
                ],
                0.90,
                0.26,
                0.08,
            ),
            Self::Afterburner => PresetScene::new(
                BoundaryConfig::wind_tunnel(0.80),
                vec![
                    ShapeGpu::rect_from_corners([0.32, 0.0], [0.48, 0.32]),
                    ShapeGpu::rect_from_corners([0.32, 0.68], [0.48, 1.0]),
                    ShapeGpu::circle(0.24, 0.50, 0.044),
                ],
                vec![
                    EmitterGpu::fuel_jet([0.16, 0.455], [1.0, 0.0], 0.55, 0.026, 1.25),
                    EmitterGpu::fuel_jet([0.16, 0.545], [1.0, 0.0], 0.55, 0.026, 1.25),
                    EmitterGpu::thermal([0.305, 0.50], 0.028, 1.50),
                ],
                0.25,
                0.25,
                0.09,
            ),
            Self::VenturiJet => PresetScene::new(
                BoundaryConfig::wind_tunnel(0.75),
                vec![
                    ShapeGpu::rect_from_corners([0.30, 0.0], [0.46, 0.36]),
                    ShapeGpu::rect_from_corners([0.30, 0.64], [0.46, 1.0]),
                ],
                vec![
                    smoke(0.10, 0.40, 0.018, 0.80, 0),
                    smoke(0.10, 0.50, 0.018, 0.80, 4),
                    smoke(0.10, 0.60, 0.018, 0.80, 3),
                ],
                1.70,
                0.40,
                0.05,
            ),
            Self::TwinJets => PresetScene::new(
                BoundaryConfig::closed(),
                Vec::new(),
                vec![
                    EmitterGpu::smoke_jet([0.16, 0.46], [0.98, 0.18], 1.10, 0.034, 0.90, swatch(0)),
                    EmitterGpu::smoke_jet(
                        [0.84, 0.54],
                        [-0.98, -0.18],
                        1.10,
                        0.034,
                        0.90,
                        swatch(2),
                    ),
                ],
                1.70,
                0.50,
                0.05,
            ),
            Self::TubeBank => PresetScene::new(
                BoundaryConfig::wind_tunnel(0.90),
                vec![
                    ShapeGpu::circle(0.30, 0.34, 0.055),
                    ShapeGpu::circle(0.30, 0.66, 0.055),
                    ShapeGpu::circle(0.52, 0.22, 0.055),
                    ShapeGpu::circle(0.52, 0.50, 0.055),
                    ShapeGpu::circle(0.52, 0.78, 0.055),
                ],
                vec![
                    smoke(0.10, 0.26, 0.015, 0.78, 0),
                    smoke(0.10, 0.42, 0.015, 0.78, 1),
                    smoke(0.10, 0.58, 0.015, 0.78, 2),
                    smoke(0.10, 0.74, 0.015, 0.78, 3),
                ],
                1.70,
                0.45,
                0.05,
            ),
            Self::AutorotatingRotor => {
                let mut blade =
                    ShapeGpu::rect_rotated(0.48, 0.50, 0.135, 0.018, 28.0_f32.to_radians());
                blade.set_motion(SolidMotion::Pinned);
                blade.set_density_ratio(4.0);
                PresetScene::new(
                    BoundaryConfig::wind_tunnel(1.20),
                    vec![ShapeGpu::capsule([0.12, 0.68], [0.31, 0.59], 0.028), blade],
                    vec![
                        smoke(0.09, 0.36, 0.016, 0.85, 0),
                        smoke(0.09, 0.44, 0.016, 0.85, 1),
                        smoke(0.09, 0.52, 0.016, 0.85, 2),
                    ],
                    1.60,
                    0.40,
                    0.05,
                )
            }
            Self::VortexRingCannon => PresetScene::new(
                BoundaryConfig::open_all(),
                vec![
                    ShapeGpu::capsule([0.05, 0.425], [0.16, 0.425], 0.014),
                    ShapeGpu::capsule([0.05, 0.575], [0.16, 0.575], 0.014),
                ],
                vec![
                    EmitterGpu::smoke_jet([0.10, 0.50], [1.0, 0.0], 1.45, 0.036, 1.35, swatch(0))
                        .with_rainbow(true)
                        .with_pulse(0.95, 0.24, 0.0),
                ],
                0.0,
                0.55,
                0.05,
            ),
            Self::DeLavalNozzle => PresetScene::new(
                BoundaryConfig::rocket_coflow(1.18, 0.30),
                vec![
                    ShapeGpu::capsule([0.0, 0.32], [0.20, 0.32], 0.032),
                    ShapeGpu::capsule([0.0, 0.68], [0.20, 0.68], 0.032),
                    ShapeGpu::capsule([0.20, 0.32], [0.32, 0.412], 0.032),
                    ShapeGpu::capsule([0.20, 0.68], [0.32, 0.588], 0.032),
                    ShapeGpu::capsule([0.32, 0.412], [0.48, 0.362], 0.026),
                    ShapeGpu::capsule([0.32, 0.588], [0.48, 0.638], 0.026),
                ],
                vec![smoke(0.08, 0.50, 0.022, 0.75, 0)],
                0.0,
                0.0,
                0.0,
            ),
            Self::RocketEngine => PresetScene::new(
                BoundaryConfig::rocket_coflow(1.48, 0.35),
                vec![
                    ShapeGpu::capsule([0.0, 0.32], [0.21, 0.32], 0.032),
                    ShapeGpu::capsule([0.0, 0.68], [0.21, 0.68], 0.032),
                    ShapeGpu::capsule([0.21, 0.32], [0.32, 0.410], 0.032),
                    ShapeGpu::capsule([0.21, 0.68], [0.32, 0.590], 0.032),
                    ShapeGpu::capsule([0.32, 0.410], [0.46, 0.370], 0.025),
                    ShapeGpu::capsule([0.32, 0.590], [0.46, 0.630], 0.025),
                ],
                vec![
                    EmitterGpu::fuel_jet([0.11, 0.445], [1.0, 0.0], 0.42, 0.034, 0.72),
                    EmitterGpu::fuel_jet([0.11, 0.555], [1.0, 0.0], 0.42, 0.034, 0.72),
                    EmitterGpu::thermal([0.18, 0.50], 0.038, 1.40),
                ],
                0.0,
                0.0,
                0.0,
            ),
            Self::PulseDetonation => PresetScene::new(
                BoundaryConfig::rocket_coflow(0.45, 0.18),
                vec![
                    ShapeGpu::rect_from_corners([0.0, 0.25], [0.52, 0.34]),
                    ShapeGpu::rect_from_corners([0.0, 0.66], [0.52, 0.75]),
                ],
                vec![
                    EmitterGpu::cold_fuel_jet([0.19, 0.50], [1.0, 0.0], 0.58, 0.068, 1.30, 1.85),
                    EmitterGpu::cold_fuel_jet([0.37, 0.50], [1.0, 0.0], 0.52, 0.066, 1.25, 1.85),
                    EmitterGpu::pulsed_igniter([0.09, 0.50], 0.048, 2.30, 1.55, 0.16, 0.82),
                ],
                0.0,
                0.0,
                0.0,
            ),
            Self::RotatingDetonation => {
                let cx = 0.50_f32;
                let cy = 0.50_f32;
                let r_hub = 0.125_f32;
                let r_inj = 0.195_f32;
                let n_inj = 16usize;
                let mut emitters = Vec::with_capacity(n_inj + 1);
                for k in 0..n_inj {
                    let ang = (k as f32) * std::f32::consts::TAU / (n_inj as f32);
                    let (sn, cs) = ang.sin_cos();
                    emitters.push(EmitterGpu::cold_fuel_jet(
                        [cx + r_inj * cs, cy + r_inj * sn],
                        [cs, sn],
                        0.62,
                        0.048,
                        1.25,
                        0.95,
                    ));
                }
                // Tangential one-shot pre-detonator at 12 o'clock aiming clockwise (+x).
                emitters.push(EmitterGpu::one_shot_igniter(
                    [cx, cy - 0.215],
                    [1.0, 0.0],
                    0.062,
                    2.4,
                ));
                PresetScene::new(
                    BoundaryConfig::open_all(),
                    vec![ShapeGpu::circle(cx, cy, r_hub)],
                    emitters,
                    0.0,
                    0.0,
                    0.0,
                )
            }
            Self::ScramjetCombustor => PresetScene::new(
                BoundaryConfig::wind_tunnel_mach(2.1),
                vec![
                    ShapeGpu::capsule([0.14, 0.22], [0.36, 0.34], 0.024),
                    ShapeGpu::capsule([0.36, 0.34], [0.68, 0.28], 0.024),
                    ShapeGpu::capsule([0.14, 0.78], [0.36, 0.66], 0.024),
                    ShapeGpu::capsule([0.36, 0.66], [0.68, 0.72], 0.024),
                    ShapeGpu::wedge(0.32, 0.50, 0.065, 0.028, 0.0),
                ],
                vec![
                    EmitterGpu::fuel_jet([0.40, 0.455], [1.0, 0.0], 0.55, 0.028, 1.20),
                    EmitterGpu::fuel_jet([0.40, 0.545], [1.0, 0.0], 0.55, 0.028, 1.20),
                    EmitterGpu::thermal([0.39, 0.50], 0.028, 1.65),
                ],
                0.0,
                0.0,
                0.0,
            ),
            Self::SupersonicWedge => PresetScene::new(
                BoundaryConfig::wind_tunnel_mach(2.0),
                vec![ShapeGpu::wedge(0.42, 0.50, 0.13, 0.068, 0.0)],
                vec![
                    smoke(0.08, 0.43, 0.015, 0.70, 0),
                    smoke(0.08, 0.50, 0.015, 0.70, 1),
                    smoke(0.08, 0.57, 0.015, 0.70, 2),
                ],
                0.0,
                0.0,
                0.0,
            ),
            Self::SupersonicAirfoil => PresetScene::new(
                BoundaryConfig::wind_tunnel_mach(1.65),
                vec![ShapeGpu::airfoil(
                    0.42,
                    0.50,
                    0.15,
                    0.028,
                    8.0_f32.to_radians(),
                )],
                vec![
                    smoke(0.08, 0.44, 0.015, 0.70, 0),
                    smoke(0.08, 0.50, 0.015, 0.70, 4),
                    smoke(0.08, 0.56, 0.015, 0.70, 2),
                ],
                0.0,
                0.0,
                0.0,
            ),
            Self::AcousticDoubleSlit => PresetScene::new(
                BoundaryConfig::open_all(),
                vec![
                    ShapeGpu::rect_from_corners([0.32, 0.0], [0.35, 0.336]),
                    ShapeGpu::rect_from_corners([0.32, 0.424], [0.35, 0.576]),
                    ShapeGpu::rect_from_corners([0.32, 0.664], [0.35, 1.0]),
                ],
                vec![EmitterGpu::acoustic_source(
                    [0.16, 0.50],
                    0.032,
                    2.6,
                    6.2,
                    0.0,
                )],
                0.0,
                0.0,
                0.0,
            ),
            Self::AcousticPhasedArray => {
                // 6 coherent elements spaced d = 0.08 at f = 7.0 (lambda = 0.143); progressive
                // phase lag +0.24 turns/element steers a clean beam ~25 deg upward-right.
                let emitters = (0..6)
                    .map(|k| {
                        let y = 0.30 + k as f32 * 0.08;
                        let phase_turns = (k as f32 * 0.24).rem_euclid(1.0);
                        EmitterGpu::acoustic_source([0.18, y], 0.020, 1.15, 7.0, phase_turns)
                    })
                    .collect();
                PresetScene::new(
                    BoundaryConfig::open_all(),
                    Vec::new(),
                    emitters,
                    0.0,
                    0.0,
                    0.0,
                )
            }
        };
        s.solver_mode = solver_mode;
        s
    }
}

pub struct PresetScene {
    pub solver_mode: SolverMode,
    pub boundary: BoundaryConfig,
    pub shapes: Vec<ShapeGpu>,
    pub emitters: Vec<EmitterGpu>,
    pub buoyancy: f32,
    pub vorticity: f32,
    pub temp_relax: f32,
}

impl PresetScene {
    fn new(
        boundary: BoundaryConfig,
        shapes: Vec<ShapeGpu>,
        emitters: Vec<EmitterGpu>,
        buoyancy: f32,
        vorticity: f32,
        temp_relax: f32,
    ) -> Self {
        Self {
            // build() assigns the preset's actual solver_mode after matching.
            solver_mode: SolverMode::Incompressible,
            boundary,
            shapes,
            emitters,
            buoyancy,
            vorticity,
            temp_relax,
        }
    }

    pub fn apply(
        self,
        sim: &mut SimConfig,
        fluid: &mut GpuFluid,
        scene: &mut SceneObjects,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        sim.solver_mode = self.solver_mode;
        sim.buoyancy = self.buoyancy;
        sim.vorticity = self.vorticity;
        sim.temp_relax = self.temp_relax;
        sim.paused = false;

        scene.boundary = self.boundary;
        scene.shapes = self.shapes;
        scene.emitters = self.emitters;
        scene.selection = None;
        fluid.solver_mode = self.solver_mode;
        fluid.boundary = scene.boundary.clone();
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
    #[ignore = "heavy GPU: runs all 19 presets for multiple steps (run with --ignored --test-threads=1)"]
    fn all_presets_step_cleanly_on_gpu() {
        let (device, queue) = crate::test_support::create_headless_device();

        let dims = crate::fluid::fields::GridDims::new(64, 64);
        let mut fluid = GpuFluid::new(&device, dims);
        let mut sim = SimConfig::default();
        let mut scene = SceneObjects::default();

        for id in PresetId::ALL {
            let mut enc = device.create_command_encoder(&Default::default());
            id.build().apply(&mut sim, &mut fluid, &mut scene, &mut enc);
            queue.submit(std::iter::once(enc.finish()));
            fluid.write_boundary_uniform(&queue, None, None);

            let step_dt = fluid.step_dt();
            fluid.write_solid_uniform(&queue, 0.02, &scene.shapes, None);
            let mut sim_t = 0.0_f32;
            for _ in 0..4 {
                fluid.write_emitter_uniform_at(&queue, step_dt, sim_t, &scene.emitters);
                fluid.write_step_uniforms(
                    &queue,
                    step_dt,
                    sim.vorticity,
                    sim.buoyancy,
                    sim.temp_relax,
                    crate::fluid::fields::SourceUniform::default(),
                );
                let mut enc = device.create_command_encoder(&Default::default());
                for _ in 0..5 {
                    fluid.encode_step(&mut enc, sim.vorticity, sim.buoyancy, false);
                }
                queue.submit(std::iter::once(enc.finish()));
                sim_t += step_dt * 5.0;
            }
            let mut enc = device.create_command_encoder(&Default::default());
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
                    st.max_speed > 0.02
                        && (st.max_smoke > 0.05 || st.max_temp > 1.0 || st.max_pressure > 0.02),
                    "active preset {:?} should drive flow & visual tracer/fire/wave: {:?}",
                    id,
                    st
                );
            }
        }
    }

    #[test]
    #[ignore = "heavy GPU: 2 x 90 combustion steps (run with --ignored --test-threads=1)"]
    fn combustion_presets_ignite_and_sustain_real_flames_on_gpu() {
        let (device, queue) = crate::test_support::create_headless_device();
        let dims = crate::fluid::fields::GridDims::new(64, 64);
        let mut fluid = GpuFluid::new(&device, dims);
        let mut sim = SimConfig::default();
        let mut scene = SceneObjects::default();

        for id in [PresetId::BunsenBurner, PresetId::Afterburner] {
            let mut enc = device.create_command_encoder(&Default::default());
            id.build().apply(&mut sim, &mut fluid, &mut scene, &mut enc);
            queue.submit(std::iter::once(enc.finish()));
            fluid.write_boundary_uniform(&queue, None, None);
            fluid.write_solid_uniform(&queue, 0.02, &scene.shapes, None);
            fluid.write_emitter_uniform(&queue, crate::config::FIXED_DT, &scene.emitters);
            fluid.write_step_uniforms(
                &queue,
                crate::config::FIXED_DT,
                sim.vorticity,
                sim.buoyancy,
                sim.temp_relax,
                crate::fluid::fields::SourceUniform::default(),
            );

            let mut enc = device.create_command_encoder(&Default::default());
            for _ in 0..90 {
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

            let th: Vec<[f32; 4]> = crate::test_support::readback_vec(
                &device,
                &queue,
                fluid.buffers.temperature.read(),
                dims.vel_cells(),
            );
            let max_t = th.iter().fold(0.0_f32, |m, c| m.max(c[0]));
            let max_burn = th.iter().fold(0.0_f32, |m, c| m.max(c[2]));
            let max_o2_dep = th.iter().fold(0.0_f32, |m, c| m.max(c[3]));
            let st = fluid.cached_stats();

            // Must genuinely ignite well past 300 °C (T_sim = 56) into an active >700 °C flame.
            assert!(
                max_t > 140.0 && max_burn > 0.5 && max_o2_dep > 0.15,
                "{:?} failed to ignite cleanly: max_t={max_t:.1} ({:.0} °C), max_burn={max_burn:.2}, max_o2_dep={max_o2_dep:.2}",
                id,
                20.0 + max_t * 5.0
            );
            assert!(
                st.max_speed.is_finite() && st.max_speed < 8.0,
                "{:?} became overly violent: max_speed={:.2}",
                id,
                st.max_speed
            );
        }
    }
}
