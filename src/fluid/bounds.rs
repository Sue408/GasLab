//! Single source of truth for the reactive Euler ideal-gas constants and state bounds.
//! WGSL constants are injected into `compressible.wgsl` at module load from this file.

pub const GAMMA: f32 = 1.4;
pub const GM1: f32 = GAMMA - 1.0;
pub const RHO_AMB: f32 = 1.0;
pub const P_AMB: f32 = 1.0 / GAMMA;
pub const E_AMB: f32 = P_AMB / GM1;

/// Allowed conserved/primitive state box. The temperature cap couples pressure to density:
/// `p <= rho * P_AMB * THETA_MAX`, so sound speed `c = sqrt(THETA_MAX)` bounds the CFL budget.
pub const RHO_MIN: f32 = 0.04;
pub const RHO_MAX: f32 = 12.0;
pub const P_MIN: f32 = 0.015;
pub const P_MAX: f32 = 16.0;
pub const THETA_MAX: f32 = 24.0;
pub const VEL_MAX: f32 = 4.0;
/// Premixed reaction heat release per unit fuel mass (normalized by rho0*c0^2).
pub const Q_CHEM: f32 = 7.2;

/// Explicit SSP-RK2 CFL cap guaranteed by `euler_cfl_schedule` for every allowed state.
pub const CFL_MAX: f32 = 0.40;
pub const MAX_SOUND_SPEED: f32 = 4.898_979_5; // sqrt(THETA_MAX)
pub const MAX_WAVE_SPEED: f32 = VEL_MAX + MAX_SOUND_SPEED;

pub fn max_pressure_at(rho: f32) -> f32 {
    P_MAX.min(rho * P_AMB * THETA_MAX)
}

pub fn wgsl_constants() -> String {
    format!(
        "const GAMMA: f32 = {GAMMA:?};\n\
         const GM1: f32 = {GM1:?};\n\
         const RHO_AMB: f32 = {RHO_AMB:?};\n\
         const P_AMB: f32 = {P_AMB:?};\n\
         const E_AMB: f32 = {E_AMB:?};\n\
         const RHO_MIN: f32 = {RHO_MIN:?};\n\
         const RHO_MAX: f32 = {RHO_MAX:?};\n\
         const P_MIN: f32 = {P_MIN:?};\n\
         const P_MAX: f32 = {P_MAX:?};\n\
         const THETA_MAX: f32 = {THETA_MAX:?};\n\
         const VEL_MAX: f32 = {VEL_MAX:?};\n\
         const Q_CHEM: f32 = {Q_CHEM:?};\n"
    )
}

pub fn inject_wgsl(src: &str) -> String {
    const MARKER: &str = "// __EULER_BOUNDS__";
    assert!(
        src.contains(MARKER),
        "compressible shader is missing // __EULER_BOUNDS__ marker"
    );
    src.replacen(MARKER, &wgsl_constants(), 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sound_speed_and_pressure_caps_match_thermo_bounds() {
        assert!((MAX_SOUND_SPEED - THETA_MAX.sqrt()).abs() < 1e-6);
        assert!((GAMMA * P_AMB - 1.0).abs() < 1e-6);
        for rho in [RHO_MIN, 0.5, 1.0, 4.0, RHO_MAX] {
            let p_hi = max_pressure_at(rho);
            assert!(p_hi >= P_MIN);
            assert!(p_hi <= P_MAX);
            let c = (GAMMA * p_hi / rho).sqrt();
            assert!(c <= MAX_SOUND_SPEED + 1e-4);
        }
    }

    #[test]
    fn wgsl_injection_contains_single_source_bounds() {
        let injected = inject_wgsl("// __EULER_BOUNDS__\nfn f() {}");
        assert!(injected.contains(&format!("const P_MAX: f32 = {P_MAX:?};")));
        assert!(injected.contains(&format!("const THETA_MAX: f32 = {THETA_MAX:?};")));
        assert!(injected.contains(&format!("const VEL_MAX: f32 = {VEL_MAX:?};")));
        assert!(!injected.contains("__EULER_BOUNDS__"));
    }
}
