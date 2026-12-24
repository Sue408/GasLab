//! Analytical / standard-case reference solutions used by the M4 validation suite.

use std::f64::consts::PI;

pub const GAMMA: f64 = crate::fluid::bounds::GAMMA as f64;
pub const GM1: f64 = GAMMA - 1.0;
pub const P_AMB: f64 = crate::fluid::bounds::P_AMB as f64;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prim {
    pub rho: f64,
    pub u: f64,
    pub v: f64,
    pub p: f64,
}

impl Prim {
    pub fn conserved(self) -> [f32; 4] {
        let e = self.p / GM1 + 0.5 * self.rho * (self.u * self.u + self.v * self.v);
        [
            self.rho as f32,
            (self.rho * self.u) as f32,
            (self.rho * self.v) as f32,
            e as f32,
        ]
    }
}

pub fn conserved_to_prim(u: [f32; 4]) -> Prim {
    let rho = f64::from(u[0]);
    let inv = if rho.abs() > 1e-30 { 1.0 / rho } else { 0.0 };
    let ux = f64::from(u[1]) * inv;
    let vy = f64::from(u[2]) * inv;
    let p = GM1 * (f64::from(u[3]) - 0.5 * rho * (ux * ux + vy * vy));
    Prim {
        rho,
        u: ux,
        v: vy,
        p,
    }
}

// --- Incompressible analytical cases ---

pub fn taylor_green_velocity(x: f64, y: f64) -> (f64, f64) {
    (
        (PI * x).sin() * (PI * y).cos(),
        -(PI * x).cos() * (PI * y).sin(),
    )
}

pub fn thermal_mode(x: f64, y: f64, amplitude: f64, alpha: f64, t: f64) -> f64 {
    amplitude * (-alpha * (2.0 * PI * PI) * t).exp() * (PI * x).cos() * (PI * y).cos()
}

// --- Sod shock tube (gamma = 1.4, left 1/0/1, right 0.125/0/0.1) ---

#[derive(Debug, Clone, Copy)]
pub struct SodExact {
    pub p_star: f64,
    pub u_star: f64,
    pub rho_star_l: f64,
    pub rho_star_r: f64,
    pub shock_speed: f64,
    pub left: Prim,
    pub right: Prim,
    head_speed: f64,
    tail_speed: f64,
    c_left: f64,
}

impl SodExact {
    pub fn new() -> Self {
        let left = Prim {
            rho: 1.0,
            u: 0.0,
            v: 0.0,
            p: 1.0,
        };
        let right = Prim {
            rho: 0.125,
            u: 0.0,
            v: 0.0,
            p: 0.1,
        };
        let c_left = (GAMMA * left.p / left.rho).sqrt();
        let c_right = (GAMMA * right.p / right.rho).sqrt();
        let a_r = 2.0 / ((GAMMA + 1.0) * right.rho);
        let b_r = (GAMMA - 1.0) / (GAMMA + 1.0) * right.p;
        let f_left = |p: f64| {
            2.0 * c_left / (GAMMA - 1.0) * ((p / left.p).powf((GAMMA - 1.0) / (2.0 * GAMMA)) - 1.0)
        };
        let df_left =
            |p: f64| (p / left.p).powf(-(GAMMA + 1.0) / (2.0 * GAMMA)) / (left.rho * c_left);
        let f_right = |p: f64| (p - right.p) * (a_r / (p + b_r)).sqrt();
        let df_right = |p: f64| (a_r / (p + b_r)).sqrt() * (1.0 - 0.5 * (p - right.p) / (p + b_r));
        let mut p_star = 0.3_f64;
        for _ in 0..60 {
            let f = f_left(p_star) + f_right(p_star) + right.u - left.u;
            let df = df_left(p_star) + df_right(p_star);
            let step = f / df;
            p_star -= step;
            if step.abs() < 1e-14 {
                break;
            }
        }
        let u_star = 0.5 * (left.u + right.u) + 0.5 * (f_right(p_star) - f_left(p_star));
        let rho_star_l = left.rho * (p_star / left.p).powf(1.0 / GAMMA);
        let p_ratio = p_star / right.p;
        let rho_star_r = right.rho * (p_ratio + (GAMMA - 1.0) / (GAMMA + 1.0))
            / ((GAMMA - 1.0) / (GAMMA + 1.0) * p_ratio + 1.0);
        let shock_speed = right.u
            + c_right
                * (((GAMMA + 1.0) / (2.0 * GAMMA)) * p_ratio + (GAMMA - 1.0) / (2.0 * GAMMA))
                    .sqrt();
        let c_star_l = c_left * (p_star / left.p).powf((GAMMA - 1.0) / (2.0 * GAMMA));
        Self {
            p_star,
            u_star,
            rho_star_l,
            rho_star_r,
            shock_speed,
            left,
            right,
            head_speed: left.u - c_left,
            tail_speed: u_star - c_star_l,
            c_left,
        }
    }

    pub fn shock_position(&self, t: f64) -> f64 {
        0.5 + self.shock_speed * t
    }

    pub fn sample(&self, x: f64, t: f64) -> Prim {
        let xi = (x - 0.5) / t;
        if xi <= self.head_speed {
            return self.left;
        }
        if xi <= self.tail_speed {
            let c = 2.0 / (GAMMA + 1.0) * (self.c_left - 0.5 * (GAMMA - 1.0) * xi);
            let u = 2.0 / (GAMMA + 1.0) * (self.c_left + xi);
            let rho = self.left.rho * (c / self.c_left).powf(2.0 / (GAMMA - 1.0));
            let p = self.left.p * (c / self.c_left).powf(2.0 * GAMMA / (GAMMA - 1.0));
            return Prim { rho, u, v: 0.0, p };
        }
        if xi <= self.u_star {
            return Prim {
                rho: self.rho_star_l,
                u: self.u_star,
                v: 0.0,
                p: self.p_star,
            };
        }
        if xi <= self.shock_speed {
            return Prim {
                rho: self.rho_star_r,
                u: self.u_star,
                v: 0.0,
                p: self.p_star,
            };
        }
        self.right
    }
}

impl Default for SodExact {
    fn default() -> Self {
        Self::new()
    }
}

// --- Isentropic vortex (ambient rho=1, p=1/gamma so c0=1) ---

pub const VORTEX_MACH: f64 = 0.5;
pub const VORTEX_RADIUS: f64 = 0.05;
pub const VORTEX_A: f64 = 0.4;
pub const VORTEX_X0: f64 = 0.4;
pub const VORTEX_Y0: f64 = 0.5;
pub const VORTEX_T: f64 = 0.5;

pub fn vortex_prim(x: f64, y: f64, t: f64) -> Prim {
    let cx = VORTEX_X0 + VORTEX_MACH * t;
    let cy = VORTEX_Y0;
    let dx = (x - cx) / VORTEX_RADIUS;
    let dy = (y - cy) / VORTEX_RADIUS;
    let r2 = dx * dx + dy * dy;
    let env = (0.5 * (1.0 - r2)).exp();
    let theta = 1.0 - 0.5 * GM1 * VORTEX_A * VORTEX_A * (1.0 - r2).exp();
    let rho = theta.powf(1.0 / GM1);
    let p = P_AMB * theta.powf(GAMMA / GM1);
    let du = -VORTEX_A * env * (y - cy) / VORTEX_RADIUS;
    let dv = VORTEX_A * env * (x - cx) / VORTEX_RADIUS;
    Prim {
        rho,
        u: VORTEX_MACH + du,
        v: dv,
        p,
    }
}

// --- Supersonic wedge oblique shock (theta-beta-Mach) ---

pub fn theta_beta_mach_theta(mach: f64, beta: f64, gamma: f64) -> f64 {
    let m2 = mach * mach;
    let sb = beta.sin();
    let tb = beta.tan();
    let num = 2.0 * (m2 * sb * sb - 1.0);
    let den = m2 * (gamma + (2.0 * beta).cos()) + 2.0;
    let t = num / (tb * den);
    t.atan()
}

/// Ideal-gas Chapman-Jouguet detonation state for ambient `rho0 = 1`, `c0 = 1`, `p0 = P_AMB`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CjDetonation {
    pub mach: f64,
    pub pressure: f64,
    pub density: f64,
    pub theta: f64,
    pub sound_speed: f64,
    pub particle_velocity: f64,
}

pub fn cj_detonation(gamma: f64, q: f64) -> CjDetonation {
    let alpha = (gamma * gamma - 1.0) * q;
    let m2 = 1.0 + alpha + (alpha * alpha + 2.0 * alpha).sqrt();
    let mach = m2.sqrt();
    let density = (gamma + 1.0) * m2 / (1.0 + gamma * m2);
    let pressure = m2 / (gamma * density);
    let sound_speed = mach / density;
    CjDetonation {
        mach,
        pressure,
        density,
        theta: pressure / (density * P_AMB),
        sound_speed,
        particle_velocity: mach - sound_speed,
    }
}

pub fn oblique_shock_beta(mach: f64, theta: f64, gamma: f64) -> f64 {
    let beta_min = (1.0 / mach).asin() + 1e-6;
    let beta_max = std::f64::consts::FRAC_PI_2 - 1e-6;
    let mut lo = beta_min;
    let mut hi = beta_max;
    // Find the weak-shock root: theta(beta) rises from 0 at the Mach angle, peaks, then falls to 0.
    let mut bracket = None;
    let samples = 2000;
    let mut prev_b = beta_min;
    let mut prev_theta = theta_beta_mach_theta(mach, prev_b, gamma);
    for k in 1..=samples {
        let b = beta_min + (beta_max - beta_min) * k as f64 / samples as f64;
        let t = theta_beta_mach_theta(mach, b, gamma);
        if prev_theta <= theta && t >= theta {
            bracket = Some((prev_b, b));
            break;
        }
        prev_b = b;
        prev_theta = t;
    }
    if let Some((a, b)) = bracket {
        lo = a;
        hi = b;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if theta_beta_mach_theta(mach, mid, gamma) < theta {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

pub fn oblique_post_shock_rho(mach: f64, beta: f64, gamma: f64) -> f64 {
    let mn1 = mach * beta.sin();
    let mn2 = mn1 * mn1;
    (gamma + 1.0) * mn2 / ((gamma - 1.0) * mn2 + 2.0)
}

pub fn oblique_post_shock_pressure_ratio(mach: f64, beta: f64, gamma: f64) -> f64 {
    let mn1 = mach * beta.sin();
    let mn2 = mn1 * mn1;
    1.0 + 2.0 * gamma / (gamma + 1.0) * (mn2 - 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sod_star_state_matches_reference_values() {
        let sod = SodExact::new();
        assert!((sod.p_star - 0.30313).abs() < 2e-4, "p*={}", sod.p_star);
        assert!((sod.u_star - 0.92745).abs() < 2e-4, "u*={}", sod.u_star);
        assert!((sod.rho_star_l - 0.42632).abs() < 2e-4);
        assert!((sod.rho_star_r - 0.26557).abs() < 2e-4);
        assert!((sod.shock_speed - 1.7522).abs() < 2e-3);
    }

    #[test]
    fn isentropic_vortex_is_continuous_and_near_ambient_far_away() {
        let far = vortex_prim(0.9, 0.1, 0.0);
        assert!((far.rho - 1.0).abs() < 1e-6);
        assert!((far.p - P_AMB).abs() < 1e-6);
        assert!((far.u - VORTEX_MACH).abs() < 1e-6);
        let core = vortex_prim(VORTEX_X0, VORTEX_Y0, 0.0);
        assert!(core.rho < 1.0 && core.p < P_AMB);
        assert!((core.u - VORTEX_MACH).abs() < 1e-9);
    }

    #[test]
    fn cj_detonation_matches_qchem_reference() {
        let cj = cj_detonation(1.4, f64::from(crate::fluid::bounds::Q_CHEM));
        assert!((cj.mach - 3.97).abs() < 0.05, "M_CJ={}", cj.mach);
        assert!((cj.pressure - 6.86).abs() < 0.1, "p_CJ={}", cj.pressure);
        assert!(cj.density > 1.6 && cj.density < 1.7);
        assert!(cj.particle_velocity > 1.5 && cj.particle_velocity < 1.6);
    }

    #[test]
    fn oblique_shock_beta_matches_mach2_ten_degree_table() {
        let beta = oblique_shock_beta(2.0, 10.0_f64.to_radians(), 1.4);
        let deg = beta.to_degrees();
        assert!((deg - 39.31).abs() < 0.2, "beta={deg}");
        let rho_ratio = oblique_post_shock_rho(2.0, beta, 1.4);
        assert!(rho_ratio > 1.4 && rho_ratio < 1.6);
    }
}
