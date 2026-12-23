use crate::config::{SimConfig, SolverMode};
use crate::fluid::boundary::BoundaryKind;
use crate::fluid::fields::SimStats;
use crate::scene::SceneObjects;

/// Standard sea-level air reference constants matching the dimensionless solvers.
pub const AIR_RHO0: f32 = 1.225; // kg/m^3
pub const AIR_C0: f32 = 343.0; // m/s
pub const AIR_P0_KPA: f32 = 101.325; // kPa
pub const AIR_T0_K: f32 = 293.15; // K (20 °C)
pub const AIR_T0_C: f32 = 20.0; // °C
pub const AIR_GAMMA: f32 = 1.4;
/// 1 unit of dimensionless thermal delta maps to 100 K in Low-Mach mode.
pub const LOW_MACH_DELTA_T_K: f32 = 100.0;
/// Maximum interactive physical kinematic viscosity in simulation units (domain^2 / s).
pub const MAX_SIM_VISCOSITY: f32 = 0.006;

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
        let l = domain_m.max(0.05);
        // Characteristic speed: prefer highest inflow boundary speed, else current peak flow speed.
        let inflow_u = scene
            .boundary
            .ports
            .iter()
            .filter(|p| p.kind == BoundaryKind::Inflow)
            .map(|p| p.speed)
            .fold(0.0_f32, f32::max);
        let u_sim = if inflow_u > 0.02 {
            inflow_u
        } else {
            stats.max_speed.max(0.25)
        };
        // Characteristic length: prefer first obstacle diameter/chord, else 15% of chamber width.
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

        let u_ms = u_sim * l;
        let d_m = d_sim * l;
        let dt_max = stats.max_temp.abs().max(stats.min_temp.abs());
        let ri = if u_sim > 0.05 {
            (sim.buoyancy * dt_max * d_sim) / (u_sim * u_sim)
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

    /// Computes simulation viscosity corresponding to a target Reynolds number `target_re`.
    pub fn sim_viscosity_for_re(&self, target_re: f32) -> f32 {
        let u_sim = self.char_u_ms / self.domain_m;
        let d_sim = self.char_d_m / self.domain_m;
        ((u_sim * d_sim) / target_re.clamp(5.0, 2500.0)).clamp(0.0, MAX_SIM_VISCOSITY)
    }

    pub fn re_regime_label(re: f32) -> &'static str {
        if re < 45.0 {
            "Laminar"
        } else if re < 300.0 {
            "Vortex Street"
        } else {
            "Turbulent"
        }
    }
}

pub fn format_inflow_setting(speed: f32, mode: SolverMode, domain_m: f32) -> String {
    match mode {
        SolverMode::Incompressible => format!("{:.2} m/s", speed * domain_m),
        SolverMode::Compressible => {
            if speed <= 1.15 {
                let p_ratio = 1.0 + 3.2 * speed * speed;
                format!("p₀/p∞ {p_ratio:.2}×")
            } else {
                format!("Ma {speed:.2}")
            }
        }
    }
}

pub fn format_nu_cm2s(sim_viscosity: f32, domain_m: f32) -> String {
    if sim_viscosity <= 1e-7 {
        "Inviscid".to_owned()
    } else {
        let cm2_s = sim_viscosity * domain_m * domain_m * 1e4;
        format!("{cm2_s:.1} cm²/s")
    }
}

pub fn low_mach_dp_pa(p_sim: f32, domain_m: f32) -> f32 {
    p_sim * AIR_RHO0 * domain_m * domain_m
}

pub fn low_mach_temp_c(t_rel: f32) -> f32 {
    AIR_T0_C + t_rel * LOW_MACH_DELTA_T_K
}

pub fn comp_pressure_kpa(p_rel: f32) -> f32 {
    (AIR_P0_KPA * (1.0 + AIR_GAMMA * p_rel)).max(0.0)
}

pub fn comp_temp_k(t_rel: f32) -> f32 {
    (AIR_T0_K * (1.0 + t_rel)).max(1.0)
}

pub fn format_topbar_science(
    sim: &SimConfig,
    scene: &SceneObjects,
    stats: SimStats,
    domain_m: f32,
) -> String {
    match sim.solver_mode {
        SolverMode::Compressible => {
            let max_in = scene
                .boundary
                .ports
                .iter()
                .filter(|p| p.kind == BoundaryKind::Inflow)
                .map(|p| p.speed)
                .fold(0.0_f32, f32::max);
            let inlet = if max_in > 0.01 {
                format_inflow_setting(max_in, SolverMode::Compressible, domain_m)
            } else {
                format!("L = {domain_m:.2} m")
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
    let speed = (stats.probe_u * stats.probe_u + stats.probe_v * stats.probe_v).sqrt();
    match mode {
        SolverMode::Compressible => {
            let ma = stats.probe_aux2.max(0.0);
            let p_kpa = comp_pressure_kpa(stats.probe_p);
            let t_k = comp_temp_k(stats.probe_temp);
            let rho = (1.0 + stats.probe_aux1).max(0.0);
            Some(format!(
                "Ma {ma:.2}  ·  p {p_kpa:.1} kPa  ·  T {t_k:.0} K  ·  ρ/ρ₀ {rho:.2}"
            ))
        }
        SolverMode::Incompressible => {
            let u_ms = speed * domain_m;
            let dp_pa = low_mach_dp_pa(stats.probe_p, domain_m);
            let t_c = low_mach_temp_c(stats.probe_temp);
            let w = stats.probe_vort;
            Some(format!(
                "|u| {u_ms:.2} m/s  ·  Δp {dp_pa:+.2} Pa  ·  T {t_c:.0} °C  ·  ω {w:+.0} s⁻¹"
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

        // Ambient compressible conditions match 101.325 kPa and 293.15 K
        assert!((comp_pressure_kpa(0.0) - AIR_P0_KPA).abs() < 1e-3);
        assert!((comp_temp_k(0.0) - AIR_T0_K).abs() < 1e-3);
    }
}
