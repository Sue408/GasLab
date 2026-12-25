//! Single source of physical-unit and dimensionless-scale conversions.
//! Solver core stays in normalized [0,1]^2 coordinates with rho0 = 1.

use crate::config::{SimConfig, SolverMode};
use crate::fluid::boundary::{BoundaryEdge, BoundaryKind, InflowMode};
use crate::fluid::fields::SimStats;
use crate::fluid::forces::SolidForceGpu;
use crate::scene::SceneObjects;

pub const AIR_RHO0: f32 = 1.225; // kg/m^3
pub const AIR_C0: f32 = 343.0; // m/s
pub const AIR_P0_KPA: f32 = 101.325; // kPa
pub const AIR_T0_K: f32 = 293.15; // K (20 C)
pub const AIR_T0_C: f32 = 20.0; // C
pub const AIR_GAMMA: f32 = 1.4;

/// One dimensionless temperature unit maps to 5 K (TEMP_MIN=-40 -> -180 °C, TEMP_MAX=280 -> 1420 °C).
pub const DT_SCALE_K: f32 = 5.0;
/// Interactive kinematic viscosity limit in simulation units (domain^2 / s).
pub const MAX_SIM_VISCOSITY: f32 = 0.006;

/// Physical air reference diffusivities converted into simulation units by 1 / L^2.
pub const THERMAL_DIFF_M2S: f32 = 2.2e-5;
pub const FUEL_DIFF_M2S: f32 = 5.0e-6;

/// Heat brush core rate in T_sim / s per unit strength.
pub const HEAT_SOURCE_RATE_SIM: f32 = 28.0;
/// Maximum passive smoke concentration (dimensionless saturation cap).
pub const SMOKE_MAX: f32 = 1.5;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scales {
    pub domain_m: f32,
    pub rho0_kg_m3: f32,
    pub t0_k: f32,
    pub dt_scale_k: f32,
    pub c0_mps: f32,
}

impl Default for Scales {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl Scales {
    pub fn new(domain_m: f32) -> Self {
        Self {
            domain_m: domain_m.clamp(0.05, 10.0),
            rho0_kg_m3: AIR_RHO0,
            t0_k: AIR_T0_K,
            dt_scale_k: DT_SCALE_K,
            c0_mps: AIR_C0,
        }
    }

    pub fn sim_speed_to_ms(self, u_sim: f32) -> f32 {
        u_sim * self.domain_m
    }

    pub fn ms_to_sim_speed(self, u_ms: f32) -> f32 {
        u_ms / self.domain_m
    }

    pub fn sim_viscosity_to_cm2s(self, nu_sim: f32) -> f32 {
        nu_sim * self.domain_m * self.domain_m * 1e4
    }

    pub fn sim_pressure_to_pa(self, p_sim: f32) -> f32 {
        p_sim * self.rho0_kg_m3 * self.domain_m * self.domain_m
    }

    pub fn sim_temp_to_k(self, t_sim: f32) -> f32 {
        (self.t0_k + t_sim * self.dt_scale_k).max(0.0)
    }

    pub fn sim_temp_to_c(self, t_sim: f32) -> f32 {
        (self.sim_temp_to_k(t_sim) - 273.15).max(-273.15)
    }

    /// Physical buoyancy reference acceleration (m/s^2 per T_sim = 1) to simulation coefficient.
    pub fn ref_accel_to_sim(self, a_ref_mps2: f32) -> f32 {
        a_ref_mps2 / self.domain_m
    }

    pub fn heat_kps_to_sim(self, rate_kps: f32) -> f32 {
        rate_kps / self.dt_scale_k
    }

    pub fn heat_sim_to_kps(self, rate_sim: f32) -> f32 {
        rate_sim * self.dt_scale_k
    }

    pub fn thermal_diff_sim(self) -> f32 {
        THERMAL_DIFF_M2S / (self.domain_m * self.domain_m)
    }

    pub fn fuel_diff_sim(self) -> f32 {
        FUEL_DIFF_M2S / (self.domain_m * self.domain_m)
    }

    /// For compressible p_rel is (p - p_ambient) normalized by rho0*c0^2.
    pub fn comp_pressure_kpa(self, p_rel: f32) -> f32 {
        (AIR_P0_KPA * (1.0 + AIR_GAMMA * p_rel)).max(0.0)
    }

    /// For compressible t_rel is T / T_ambient - 1.
    pub fn comp_temp_k(self, t_rel: f32) -> f32 {
        (self.t0_k * (1.0 + t_rel)).max(1.0)
    }

    pub fn comp_temp_c(self, t_rel: f32) -> f32 {
        (self.comp_temp_k(t_rel) - 273.15).max(-273.15)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FlowDiagnostics {
    pub domain_m: f32,
    pub char_u_ms: f32,
    pub char_d_m: f32,
    pub reynolds: Option<f32>,
    pub grid_limited: bool,
    pub richardson: f32,
}

impl FlowDiagnostics {
    pub fn compute(sim: &SimConfig, scene: &SceneObjects, stats: SimStats, domain_m: f32) -> Self {
        let scales = Scales::new(domain_m);
        let l = scales.domain_m;
        let inflow_sim = scene
            .boundary
            .ports
            .iter()
            .filter(|p| p.kind == BoundaryKind::Inflow)
            .map(|p| p.speed)
            .fold(0.0_f32, f32::max);
        // Characteristic speed is a physical solver velocity; in compressible mode
        // `max_speed` carries Mach, so always use `max_velocity` here.
        let u_sim = if inflow_sim > 0.02 {
            inflow_sim
        } else {
            stats.max_velocity.max(0.25)
        };
        let d_sim = scene
            .shapes
            .first()
            .map(|s| {
                if s.is_circle() {
                    s.geom[2] * 2.0
                } else {
                    (s.geom[2] * 2.0).max(s.geom[3] * 2.0)
                }
            })
            .unwrap_or(0.15)
            .clamp(0.02, 0.90);

        let dx = 1.0 / sim.vel_grid.max(32) as f32;
        let re_grid_cap = 3.0 * (d_sim / dx);
        let (reynolds, grid_limited) = if sim.viscosity > 1e-7 {
            let re = (u_sim * d_sim) / sim.viscosity;
            (Some(re), re > re_grid_cap)
        } else {
            (None, true)
        };

        let u_ms = scales.sim_speed_to_ms(u_sim);
        let d_m = l * d_sim;
        let dt_max = stats.max_temp.abs().max(stats.min_temp.abs());
        let a_sim = scales.ref_accel_to_sim(sim.buoyancy);
        let ri = if u_sim > 0.05 {
            (a_sim * dt_max * d_sim) / (u_sim * u_sim)
        } else {
            0.0
        };

        Self {
            domain_m: l,
            char_u_ms: u_ms,
            char_d_m: d_m,
            reynolds,
            grid_limited,
            richardson: ri,
        }
    }

    pub fn sim_viscosity_for_re(&self, target_re: f32) -> f32 {
        let u_sim = self.char_u_ms / self.domain_m;
        let d_sim = self.char_d_m / self.domain_m;
        ((u_sim * d_sim) / target_re.clamp(5.0, 2500.0)).clamp(0.0, MAX_SIM_VISCOSITY)
    }

    pub fn re_regime_label(re: f32) -> &'static str {
        if re < 45.0 {
            "Laminar"
        } else if re < 300.0 {
            "Vortex shedding"
        } else {
            "2D Re > 300"
        }
    }
}

pub fn format_inflow_setting_explicit(
    speed: f32,
    solver_mode: SolverMode,
    inflow_mode: InflowMode,
    domain_m: f32,
) -> String {
    match solver_mode {
        SolverMode::Incompressible => format!("{:.2} m/s", speed * domain_m),
        SolverMode::Compressible => match inflow_mode {
            InflowMode::MachFreestream => format!("Ma {speed:.2}"),
            InflowMode::TotalPressurePlenum => {
                let p_ratio = 1.0 + 3.2 * speed * speed;
                format!("p₀/p∞ {p_ratio:.2}×")
            }
        },
    }
}

pub fn format_nu_cm2s(sim_viscosity: f32, domain_m: f32) -> String {
    if sim_viscosity <= 1e-7 {
        "Inviscid".to_owned()
    } else {
        let scales = Scales::new(domain_m);
        format!("{:.1} cm²/s", scales.sim_viscosity_to_cm2s(sim_viscosity))
    }
}

/// Physical 2D aerodynamic loads (per unit span) & dimensionless coefficients for a solid body.
#[derive(Debug, Clone, Copy, Default)]
pub struct AeroForces {
    /// Net force vector in UV screen coordinates (N/m): +x right, +y down.
    pub fx_nm: f32,
    pub fy_nm: f32,
    /// Lift perpendicular to freestream (positive = upward for Left->Right flow), N/m.
    pub lift_nm: f32,
    /// Drag along freestream direction (positive = downstream), N/m.
    pub drag_nm: f32,
    /// Pitching torque about centroid (positive = nose-up for Left->Right flow), N·m/m.
    pub torque_nmm: f32,
    pub cl: Option<f32>,
    pub cd: Option<f32>,
    pub l_over_d: Option<f32>,
    pub flow_dir: [f32; 2],
    pub lift_dir: [f32; 2],
}

pub fn compute_aero_forces(
    raw: SolidForceGpu,
    solver_mode: SolverMode,
    scene: &SceneObjects,
    stats: SimStats,
    domain_m: f32,
) -> AeroForces {
    let l = Scales::new(domain_m).domain_m;
    let mut fx_in = 0.0_f32;
    let mut fy_in = 0.0_f32;
    let mut max_inflow = 0.0_f32;
    let mut mach_inflow = 0.0_f32;
    for port in &scene.boundary.ports {
        if port.kind != BoundaryKind::Inflow {
            continue;
        }
        let w = port.speed * f32::from(port.b1.saturating_sub(port.b0));
        match port.edge {
            BoundaryEdge::Left => fx_in += w,
            BoundaryEdge::Right => fx_in -= w,
            BoundaryEdge::Top => fy_in += w,
            BoundaryEdge::Bottom => fy_in -= w,
        }
        max_inflow = max_inflow.max(port.speed);
        if port.inflow_mode == InflowMode::MachFreestream {
            mach_inflow = mach_inflow.max(port.speed);
        }
    }
    let dir_len = (fx_in * fx_in + fy_in * fy_in).sqrt();
    let flow_dir = if dir_len > 1e-4 {
        [fx_in / dir_len, fy_in / dir_len]
    } else {
        [1.0, 0.0]
    };
    let lift_dir = [flow_dir[1], -flow_dir[0]];

    // raw is the same force/torque consumed unchanged by rigid_body integration; the scales
    // below only convert solver units to physical N/m and N·m/m for display.
    let drag_sim = raw.fx * flow_dir[0] + raw.fy * flow_dir[1];
    let lift_sim = raw.fx * lift_dir[0] + raw.fy * lift_dir[1];

    let (force_scale, torque_scale, u_ref) = match solver_mode {
        SolverMode::Incompressible => {
            let fs = AIR_RHO0 * l * l * l;
            let u = if max_inflow > 0.05 {
                max_inflow
            } else {
                stats.max_speed
            };
            (fs, fs * l, u)
        }
        SolverMode::Compressible => {
            let p_scale = AIR_P0_KPA * 1000.0 * AIR_GAMMA;
            let fs = p_scale * l;
            let u = if mach_inflow > 0.05 {
                mach_inflow
            } else {
                stats.max_speed
            };
            (fs, fs * l, u)
        }
    };

    let fx_nm = raw.fx * force_scale;
    let fy_nm = raw.fy * force_scale;
    let lift_nm = lift_sim * force_scale;
    let drag_nm = drag_sim * force_scale;
    let torque_nmm = raw.torque * torque_scale;

    let q_sim = 0.5 * u_ref * u_ref;
    let (cl, cd) = if q_sim > 1e-3 && raw.ref_len > 1e-3 {
        let denom = q_sim * raw.ref_len;
        (
            Some((lift_sim / denom).clamp(-20.0, 20.0)),
            Some((drag_sim / denom).clamp(-20.0, 20.0)),
        )
    } else {
        (None, None)
    };
    let l_over_d = if drag_nm.abs() > 1e-4 * (lift_nm.abs() + drag_nm.abs()) && drag_nm.abs() > 1e-5
    {
        Some((lift_nm / drag_nm).clamp(-99.9, 99.9))
    } else {
        None
    };

    AeroForces {
        fx_nm,
        fy_nm,
        lift_nm,
        drag_nm,
        torque_nmm,
        cl,
        cd,
        l_over_d,
        flow_dir,
        lift_dir,
    }
}

pub fn format_force_nm(f: f32) -> String {
    let a = f.abs();
    if a < 1e-5 {
        "0.00 N/m".to_owned()
    } else if a >= 1000.0 {
        format!("{:+.2} kN/m", f * 0.001)
    } else if a >= 10.0 {
        format!("{:+.1} N/m", f)
    } else if a >= 0.01 {
        format!("{:+.2} N/m", f)
    } else {
        format!("{:+.1} mN/m", f * 1000.0)
    }
}

pub fn format_torque_nmm(t: f32) -> String {
    let a = t.abs();
    if a < 1e-5 {
        "0.00 N·m/m".to_owned()
    } else if a >= 1000.0 {
        format!("{:+.2} kN·m/m", t * 0.001)
    } else if a >= 10.0 {
        format!("{:+.1} N·m/m", t)
    } else if a >= 0.01 {
        format!("{:+.2} N·m/m", t)
    } else {
        format!("{:+.1} mN·m/m", t * 1000.0)
    }
}

pub fn low_mach_dp_pa(p_sim: f32, domain_m: f32) -> f32 {
    Scales::new(domain_m).sim_pressure_to_pa(p_sim)
}

pub fn low_mach_temp_c(t_rel: f32) -> f32 {
    Scales::default().sim_temp_to_c(t_rel)
}

pub fn comp_pressure_kpa(p_rel: f32) -> f32 {
    Scales::default().comp_pressure_kpa(p_rel)
}

pub fn comp_temp_k(t_rel: f32) -> f32 {
    Scales::default().comp_temp_k(t_rel)
}

pub fn format_topbar_science(
    sim: &SimConfig,
    scene: &SceneObjects,
    stats: SimStats,
    domain_m: f32,
) -> String {
    match sim.solver_mode {
        SolverMode::Compressible => {
            let inlet_port = scene
                .boundary
                .ports
                .iter()
                .filter(|p| p.kind == BoundaryKind::Inflow)
                .max_by(|a, b| a.speed.total_cmp(&b.speed));
            let inlet = match inlet_port {
                Some(p) if p.speed > 0.01 => format_inflow_setting_explicit(
                    p.speed,
                    SolverMode::Compressible,
                    p.inflow_mode,
                    domain_m,
                ),
                _ => format!("L = {domain_m:.2} m"),
            };
            format!(
                "{inlet}  |  Ma max {:.2}  |  γ = 1.40 · c₀ = 343 m/s",
                stats.max_speed
            )
        }
        SolverMode::Incompressible => {
            let d = FlowDiagnostics::compute(sim, scene, stats, domain_m);
            let re_str = match d.reynolds {
                Some(re) if d.grid_limited => format!("Re ≈ {re:.0} (grid-limited)"),
                Some(re) => format!("Re ≈ {re:.0} ({})", FlowDiagnostics::re_regime_label(re)),
                None => "Inviscid (grid-limited)".to_owned(),
            };
            format!("L = {domain_m:.2} m  |  {re_str}")
        }
    }
}

pub fn format_live_probe(stats: SimStats, mode: SolverMode, domain_m: f32) -> Option<String> {
    if stats.probe_valid < 0.5 {
        return None;
    }
    if stats.probe_solid >= 0.5 {
        return Some("Solid obstacle · no-flow interior".to_owned());
    }
    let scales = Scales::new(domain_m);
    let speed = (stats.probe_u * stats.probe_u + stats.probe_v * stats.probe_v).sqrt();
    match mode {
        SolverMode::Compressible => {
            let ma = stats.probe_aux2.max(0.0);
            let p_kpa = scales.comp_pressure_kpa(stats.probe_p);
            let t_k = scales.comp_temp_k(stats.probe_temp);
            let rho = (1.0 + stats.probe_aux1).max(0.0);
            Some(format!(
                "Ma {ma:.2} · {p_kpa:.1} kPa · {t_k:.0} K · ρ {rho:.2}"
            ))
        }
        SolverMode::Incompressible => {
            let u_ms = scales.sim_speed_to_ms(speed);
            let dp_pa = scales.sim_pressure_to_pa(stats.probe_p);
            let t_c = scales.sim_temp_to_c(stats.probe_temp);
            let w = stats.probe_vort;
            let fuel = stats.probe_aux1.max(0.0);
            let d_o2 = stats.probe_aux2.clamp(0.0, 1.0);
            if d_o2 > 0.015 || fuel > 0.01 {
                let o2_pct = (1.0 - d_o2) * 21.0;
                Some(format!(
                    "|u| {u_ms:.2} m/s · Δp {dp_pa:+.2} Pa · {t_c:.0} °C · O₂ {o2_pct:.0}% · ω {w:+.0} s⁻¹"
                ))
            } else {
                Some(format!(
                    "|u| {u_ms:.2} m/s · Δp {dp_pa:+.2} Pa · {t_c:.0} °C · ω {w:+.0} s⁻¹"
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::FIXED_DT;
    use crate::fluid::boundary::BoundaryConfig;
    use crate::fluid::solid::ShapeGpu;

    #[test]
    fn reynolds_and_compressible_unit_conversions_are_physically_consistent() {
        let sim = SimConfig {
            viscosity: 0.001,
            ..Default::default()
        };
        let scene = SceneObjects {
            boundary: BoundaryConfig::wind_tunnel(1.0),
            shapes: vec![ShapeGpu::circle(0.3, 0.5, 0.06)],
            ..Default::default()
        };
        let diag = FlowDiagnostics::compute(&sim, &scene, SimStats::default(), 1.0);
        let re = diag.reynolds.expect("finite Re when viscosity > 0");
        assert!((re - 120.0).abs() < 1.0, "expected Re=120, got {re}");
        assert!(!diag.grid_limited);
        let inv_nu = diag.sim_viscosity_for_re(120.0);
        assert!((inv_nu - 0.001).abs() < 1e-5);

        let open_scene = SceneObjects::default();
        let mixed = SimStats {
            max_speed: 3.0,
            max_velocity: 0.5,
            ..Default::default()
        };
        let speed_diag = FlowDiagnostics::compute(&sim, &open_scene, mixed, 1.0);
        assert!((speed_diag.char_u_ms - 0.5).abs() < 1e-5);
        assert!((speed_diag.reynolds.unwrap() - 0.5 * 0.15 / 0.001).abs() < 0.01);
        assert!((comp_pressure_kpa(0.0) - AIR_P0_KPA).abs() < 1e-3);
        assert!((comp_temp_k(0.0) - AIR_T0_K).abs() < 1e-3);
    }

    #[test]
    fn temperature_and_buoyancy_scale_are_legal_and_resolution_based() {
        let scales = Scales::new(1.0);
        assert!((scales.sim_temp_to_k(0.0) - AIR_T0_K).abs() < 1e-3);
        assert!((scales.sim_temp_to_c(8.0) - 60.0).abs() < 1e-3);
        assert!((scales.sim_temp_to_c(-8.0) - (-20.0)).abs() < 1e-3);
        assert!(scales.sim_temp_to_c(-100.0) >= -273.15);
        assert!((scales.sim_temp_to_k(1.0) - (AIR_T0_K + DT_SCALE_K)).abs() < 1e-3);

        let s2 = Scales::new(2.0);
        assert!((s2.ref_accel_to_sim(1.0) - 0.5).abs() < 1e-6);
        assert!((s2.sim_speed_to_ms(1.0) - 2.0).abs() < 1e-6);
        assert!((s2.sim_pressure_to_pa(1.0) - 4.0 * AIR_RHO0).abs() < 1e-4);
        assert!((s2.heat_sim_to_kps(HEAT_SOURCE_RATE_SIM) - 140.0).abs() < 1e-4);
        let _ = FIXED_DT;
        assert_eq!(
            format_inflow_setting_explicit(
                0.95,
                SolverMode::Compressible,
                InflowMode::TotalPressurePlenum,
                1.0
            ),
            "p₀/p∞ 3.89×"
        );
        assert_eq!(
            format_inflow_setting_explicit(
                2.0,
                SolverMode::Compressible,
                InflowMode::MachFreestream,
                1.0
            ),
            "Ma 2.00"
        );
        assert_eq!(
            format_inflow_setting_explicit(
                1.0,
                SolverMode::Incompressible,
                InflowMode::TotalPressurePlenum,
                2.0
            ),
            "2.00 m/s"
        );
    }
}
