use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::fluid::fields::FluidBuffers;
use crate::fluid::pipelines::{buf_entry, make_compute, storage_entry, uniform_entry};
use crate::tool::SolidShapeKind;

pub const MAX_SOLID_SHAPES: usize = 64;
pub const DEFAULT_DRAG_TAU_SEC: f32 = 0.004;
pub const DEFAULT_SOLID_DENSITY_RATIO: f32 = 6.0;

/// Rigid-body motion constraint for an obstacle shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u32)]
pub enum SolidMotion {
    #[default]
    Fixed = 0,
    Pinned = 1,
    Free = 2,
}

impl SolidMotion {
    pub const ALL: [Self; 3] = [Self::Fixed, Self::Pinned, Self::Free];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Fixed => "Fixed",
            Self::Pinned => "Pinned",
            Self::Free => "Free",
        }
    }

    pub const fn from_bits(bits: u32) -> Self {
        match bits & 3 {
            1 => Self::Pinned,
            2 => Self::Free,
            _ => Self::Fixed,
        }
    }
}

/// Single-source WGSL SDF library prepended to solid, display, and compressible shaders.
pub const SOLID_SDF_WGSL: &str = include_str!("shaders/solid_sdf.wgsl");

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, Default, Serialize, Deserialize)]
pub struct ShapeGpu {
    pub geom: [f32; 4],  // [cx, cy, p0, p1]
    pub xform: [f32; 4], // [cos_a, sin_a, vx, vy]
    pub meta: [u32; 4],  // [kind, flags: bit0=selected, aux_bits, pad]
}

impl ShapeGpu {
    pub const fn none() -> Self {
        Self {
            geom: [0.0; 4],
            xform: [1.0, 0.0, 0.0, 0.0],
            meta: [0; 4],
        }
    }

    pub fn circle(cx: f32, cy: f32, radius: f32) -> Self {
        let r = radius.clamp(0.012, 0.45);
        Self {
            geom: [cx.clamp(0.0, 1.0), cy.clamp(0.0, 1.0), r, r],
            xform: [1.0, 0.0, 0.0, 0.0],
            meta: [SolidShapeKind::Circle.gpu_id(), 0, 0, 0],
        }
    }

    pub fn rect_rotated(cx: f32, cy: f32, hx: f32, hy: f32, angle_rad: f32) -> Self {
        let (sn, cs) = angle_rad.sin_cos();
        Self {
            geom: [
                cx.clamp(0.0, 1.0),
                cy.clamp(0.0, 1.0),
                hx.clamp(0.008, 0.48),
                hy.clamp(0.008, 0.48),
            ],
            xform: [cs, sn, 0.0, 0.0],
            meta: [SolidShapeKind::Rect.gpu_id(), 0, 0, 0],
        }
    }

    pub fn rect_from_corners(a: [f32; 2], b: [f32; 2]) -> Self {
        let x0 = a[0].min(b[0]).clamp(0.0, 1.0);
        let x1 = a[0].max(b[0]).clamp(0.0, 1.0);
        let y0 = a[1].min(b[1]).clamp(0.0, 1.0);
        let y1 = a[1].max(b[1]).clamp(0.0, 1.0);
        Self::rect_rotated(
            0.5 * (x0 + x1),
            0.5 * (y0 + y1),
            (0.5 * (x1 - x0)).clamp(0.012, 0.45),
            (0.5 * (y1 - y0)).clamp(0.012, 0.45),
            0.0,
        )
    }

    pub fn capsule(a: [f32; 2], b: [f32; 2], radius: f32) -> Self {
        let cx = 0.5 * (a[0] + b[0]);
        let cy = 0.5 * (a[1] + b[1]);
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let half_len = (0.5 * (dx * dx + dy * dy).sqrt()).clamp(0.01, 0.46);
        let angle = dy.atan2(dx);
        let (sn, cs) = angle.sin_cos();
        Self {
            geom: [
                cx.clamp(0.0, 1.0),
                cy.clamp(0.0, 1.0),
                half_len,
                radius.clamp(0.008, 0.16),
            ],
            xform: [cs, sn, 0.0, 0.0],
            meta: [SolidShapeKind::Capsule.gpu_id(), 0, 0, 0],
        }
    }

    pub fn wedge(cx: f32, cy: f32, half_len: f32, half_height: f32, angle_rad: f32) -> Self {
        let (sn, cs) = angle_rad.sin_cos();
        Self {
            geom: [
                cx.clamp(0.0, 1.0),
                cy.clamp(0.0, 1.0),
                half_len.clamp(0.02, 0.35),
                half_height.clamp(0.012, 0.25),
            ],
            xform: [cs, sn, 0.0, 0.0],
            meta: [SolidShapeKind::Wedge.gpu_id(), 0, 0, 0],
        }
    }

    pub fn airfoil(cx: f32, cy: f32, half_chord: f32, half_thick: f32, angle_rad: f32) -> Self {
        let (sn, cs) = angle_rad.sin_cos();
        Self {
            geom: [
                cx.clamp(0.0, 1.0),
                cy.clamp(0.0, 1.0),
                half_chord.clamp(0.025, 0.35),
                half_thick.clamp(0.008, 0.12),
            ],
            xform: [cs, sn, 0.0, 0.0],
            meta: [SolidShapeKind::Airfoil.gpu_id(), 0, 0, 0],
        }
    }

    pub fn from_drag(kind: SolidShapeKind, origin: [f32; 2], current: [f32; 2]) -> Option<Self> {
        let dx = current[0] - origin[0];
        let dy = current[1] - origin[1];
        let dist = (dx * dx + dy * dy).sqrt();
        match kind {
            SolidShapeKind::Circle => {
                if dist < 0.008 {
                    return None;
                }
                Some(Self::circle(origin[0], origin[1], dist))
            }
            SolidShapeKind::Rect => {
                if dx.abs() < 0.01 && dy.abs() < 0.01 {
                    return None;
                }
                Some(Self::rect_from_corners(origin, current))
            }
            SolidShapeKind::Capsule => {
                if dist < 0.012 {
                    return None;
                }
                Some(Self::capsule(origin, current, 0.015))
            }
            SolidShapeKind::Wedge => {
                if dist < 0.015 {
                    return None;
                }
                let cx = 0.5 * (origin[0] + current[0]);
                let cy = 0.5 * (origin[1] + current[1]);
                let half_len = (0.5 * dist).clamp(0.025, 0.30);
                let half_h = (half_len * 0.45).clamp(0.014, 0.18);
                Some(Self::wedge(cx, cy, half_len, half_h, dy.atan2(dx)))
            }
            SolidShapeKind::Airfoil => {
                if dist < 0.02 {
                    return None;
                }
                let cx = 0.5 * (origin[0] + current[0]);
                let cy = 0.5 * (origin[1] + current[1]);
                let half_chord = (0.5 * dist).clamp(0.03, 0.32);
                let half_thick = (half_chord * 0.20).clamp(0.009, 0.08);
                Some(Self::airfoil(cx, cy, half_chord, half_thick, dy.atan2(dx)))
            }
        }
    }

    pub fn kind(self) -> Option<SolidShapeKind> {
        SolidShapeKind::from_gpu_id(self.meta[0])
    }

    pub fn label(self) -> &'static str {
        self.kind().map_or("Solid", SolidShapeKind::label)
    }

    pub fn is_circle(self) -> bool {
        self.meta[0] == SolidShapeKind::Circle.gpu_id()
    }

    pub fn to_local(self, uv: [f32; 2]) -> [f32; 2] {
        let rx = uv[0] - self.geom[0];
        let ry = uv[1] - self.geom[1];
        let (cs, sn) = (self.xform[0], self.xform[1]);
        [cs * rx + sn * ry, -sn * rx + cs * ry]
    }

    pub fn signed_distance(self, uv: [f32; 2]) -> f32 {
        let Some(kind) = self.kind() else {
            return 1e6;
        };
        let (p0, p1) = (self.geom[2], self.geom[3]);
        if kind == SolidShapeKind::Circle {
            let rx = uv[0] - self.geom[0];
            let ry = uv[1] - self.geom[1];
            return (rx * rx + ry * ry).sqrt() - p0;
        }
        let [lx, ly] = self.to_local(uv);
        match kind {
            SolidShapeKind::Circle => unreachable!(),
            SolidShapeKind::Rect => {
                let qx = lx.abs() - p0;
                let qy = ly.abs() - p1;
                (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0)
            }
            SolidShapeKind::Capsule => {
                let qx = lx - lx.clamp(-p0, p0);
                (qx * qx + ly * ly).sqrt() - p1
            }
            SolidShapeKind::Wedge => {
                let (ex, ey) = (2.0 * p0, p1);
                let (wx, wy) = (lx + p0, ly.abs());
                let t = ((wx * ex + wy * ey) / (ex * ex + ey * ey).max(1e-8)).clamp(0.0, 1.0);
                let d_sl = ((wx - ex * t).powi(2) + (wy - ey * t).powi(2)).sqrt();
                let d_bk = ((lx - p0).powi(2) + (ly.abs() - p1).max(0.0).powi(2)).sqrt();
                let inside = (wy * ex - wx * ey <= 0.0) && (lx <= p0);
                let d = d_sl.min(d_bk);
                if inside { -d } else { d }
            }
            SolidShapeKind::Airfoil => {
                let chord = (2.0 * p0).max(1e-4);
                if lx < -p0 {
                    return ((lx + p0).powi(2) + ly * ly).sqrt();
                }
                if lx > p0 {
                    return ((lx - p0).powi(2) + ly * ly).sqrt();
                }
                let u = ((lx + p0) / chord).clamp(0.0, 1.0);
                let sq = u.max(1e-6).sqrt();
                let (u2, u3, u4) = (u * u, u * u * u, u * u * u * u);
                let yt = (p1 / 0.10)
                    * (0.2969 * sq - 0.1260 * u - 0.3516 * u2 + 0.2843 * u3 - 0.1036 * u4);
                let dydx = (p1 / (0.10 * chord))
                    * (0.14845 / sq.max(0.03) - 0.1260 - 0.7032 * u + 0.8529 * u2 - 0.4144 * u3);
                let d_surf = (ly.abs() - yt) / (1.0 + dydx * dydx).sqrt();
                if d_surf < 0.0 {
                    d_surf.max(-(lx + p0).min(p0 - lx))
                } else {
                    d_surf
                }
            }
        }
    }

    pub fn contains(self, uv: [f32; 2]) -> bool {
        self.signed_distance(uv) <= 0.0
    }

    pub fn center(self) -> [f32; 2] {
        [self.geom[0], self.geom[1]]
    }

    pub fn set_center(&mut self, uv: [f32; 2]) {
        self.geom[0] = uv[0].clamp(0.02, 0.98);
        self.geom[1] = uv[1].clamp(0.02, 0.98);
    }

    pub fn angle_deg(self) -> f32 {
        self.xform[1].atan2(self.xform[0]).to_degrees()
    }

    pub fn set_angle_deg(&mut self, deg: f32) {
        let (sn, cs) = deg.to_radians().sin_cos();
        self.xform[0] = cs;
        self.xform[1] = sn;
    }

    pub fn set_radius(&mut self, r: f32) {
        let clamped = r.clamp(0.012, 0.45);
        self.geom[2] = clamped;
        self.geom[3] = clamped;
    }

    pub fn set_half_extents(&mut self, p0: f32, p1: f32) {
        self.geom[2] = p0.clamp(0.008, 0.48);
        self.geom[3] = p1.clamp(0.008, 0.48);
    }

    pub fn adjust_size(&mut self, delta: f32) {
        match self.kind() {
            Some(SolidShapeKind::Circle) => self.set_radius(self.geom[2] + delta),
            Some(SolidShapeKind::Capsule) => {
                self.set_half_extents(self.geom[2] + delta, self.geom[3] + delta * 0.25);
            }
            _ => self.set_half_extents(self.geom[2] + delta, self.geom[3] + delta * 0.6),
        }
    }

    pub fn set_selected(&mut self, selected: bool) {
        if selected {
            self.meta[1] |= 1;
        } else {
            self.meta[1] &= !1;
        }
    }

    pub fn velocity(self) -> [f32; 2] {
        [self.xform[2], self.xform[3]]
    }

    pub fn set_velocity(&mut self, vel: [f32; 2]) {
        self.xform[2] = vel[0].clamp(-3.5, 3.5);
        self.xform[3] = vel[1].clamp(-3.5, 3.5);
    }

    pub fn motion(self) -> SolidMotion {
        SolidMotion::from_bits(self.meta[1] >> 1)
    }

    pub fn set_motion(&mut self, motion: SolidMotion) {
        self.meta[1] = (self.meta[1] & !(3u32 << 1)) | ((motion as u32) << 1);
        match motion {
            SolidMotion::Fixed => {
                self.set_velocity([0.0, 0.0]);
                self.set_omega(0.0);
            }
            SolidMotion::Pinned => {
                self.set_velocity([0.0, 0.0]);
            }
            SolidMotion::Free => {}
        }
    }

    pub fn is_dynamic(self) -> bool {
        self.motion() != SolidMotion::Fixed
    }

    /// Angular velocity in rad/s (+ = clockwise in +y-down UV coords, matching `angle_deg`).
    pub fn omega(self) -> f32 {
        let w = f32::from_bits(self.meta[2]);
        if w.is_finite() {
            w.clamp(-24.0, 24.0)
        } else {
            0.0
        }
    }

    pub fn set_omega(&mut self, omega: f32) {
        let clamped = if omega.is_finite() {
            omega.clamp(-24.0, 24.0)
        } else {
            0.0
        };
        self.meta[2] = if clamped.abs() < 1e-6 {
            0
        } else {
            clamped.to_bits()
        };
    }

    /// Clears rigid-body runtime velocity and angular velocity for persistence/clipboard copies.
    pub fn rest_state(mut self) -> Self {
        self.xform[2] = 0.0;
        self.xform[3] = 0.0;
        self.meta[2] = 0;
        self
    }

    /// Comparison key ignoring selection and dynamic-body pose/velocity/omega.
    pub fn configuration_key(self) -> Self {
        let mut clean = self.rest_state();
        clean.meta[1] &= !1;
        if clean.is_dynamic() {
            clean.geom[0] = 0.0;
            clean.geom[1] = 0.0;
            clean.xform[0] = 1.0;
            clean.xform[1] = 0.0;
        }
        clean
    }

    /// Material density relative to ambient fluid (dimensionless rho_solid / rho_fluid).
    pub fn density_ratio(self) -> f32 {
        if self.meta[3] == 0 {
            return DEFAULT_SOLID_DENSITY_RATIO;
        }
        let d = f32::from_bits(self.meta[3]);
        if d.is_finite() && d > 0.0 {
            d.clamp(0.5, 40.0)
        } else {
            DEFAULT_SOLID_DENSITY_RATIO
        }
    }

    pub fn set_density_ratio(&mut self, ratio: f32) {
        self.meta[3] = ratio.clamp(0.5, 40.0).to_bits();
    }

    /// Analytic 2D area in normalized [0, 1]^2 domain units.
    pub fn area(self) -> f32 {
        let (p0, p1) = (self.geom[2].max(1e-4), self.geom[3].max(1e-4));
        match self.kind() {
            Some(SolidShapeKind::Circle) => std::f32::consts::PI * p0 * p0,
            Some(SolidShapeKind::Rect) => 4.0 * p0 * p1,
            Some(SolidShapeKind::Capsule) => 4.0 * p0 * p1 + std::f32::consts::PI * p1 * p1,
            Some(SolidShapeKind::Wedge) => 2.0 * p0 * p1,
            Some(SolidShapeKind::Airfoil) => 2.74 * p0 * p1,
            None => 1e-4,
        }
    }

    /// Dimensionless 2D mass `m = rho_rel * area`.
    pub fn mass(self) -> f32 {
        (self.density_ratio() * self.area()).max(1e-5)
    }

    /// Dimensionless 2D moment of inertia about centroid `I = m * k_g^2`.
    pub fn moment_of_inertia(self) -> f32 {
        let (p0, p1) = (self.geom[2].max(1e-4), self.geom[3].max(1e-4));
        let m = self.mass();
        let kg2 = match self.kind() {
            Some(SolidShapeKind::Circle) => 0.5 * p0 * p0,
            Some(SolidShapeKind::Rect) => (p0 * p0 + p1 * p1) / 3.0,
            Some(SolidShapeKind::Capsule) => ((p0 + p1).powi(2) + p1 * p1) / 3.2,
            Some(SolidShapeKind::Wedge) => (p0 * p0 + p1 * p1) / 3.0,
            Some(SolidShapeKind::Airfoil) => (p0 * p0 + p1 * p1) / 3.4,
            None => 1e-4,
        };
        (m * kg2).max(1e-7)
    }

    /// Conservative circumradius around `center()` for fast broad-phase contact culling.
    pub fn bounding_radius(self) -> f32 {
        let (p0, p1) = (self.geom[2].max(1e-4), self.geom[3].max(1e-4));
        match self.kind() {
            Some(SolidShapeKind::Circle) => p0,
            Some(SolidShapeKind::Rect) | Some(SolidShapeKind::Wedge) => (p0 * p0 + p1 * p1).sqrt(),
            Some(SolidShapeKind::Capsule) => p0 + p1,
            Some(SolidShapeKind::Airfoil) => (p0 * p0 + p1 * p1).sqrt(),
            None => 0.0,
        }
    }

    pub fn local_to_world(self, local: [f32; 2]) -> [f32; 2] {
        let (cs, sn) = (self.xform[0], self.xform[1]);
        [
            self.geom[0] + cs * local[0] - sn * local[1],
            self.geom[1] + sn * local[0] + cs * local[1],
        ]
    }

    /// Outward unit normal via central finite differences of `signed_distance`.
    pub fn sdf_normal(self, uv: [f32; 2]) -> [f32; 2] {
        let eps = 1.5e-3;
        let gx =
            self.signed_distance([uv[0] + eps, uv[1]]) - self.signed_distance([uv[0] - eps, uv[1]]);
        let gy =
            self.signed_distance([uv[0], uv[1] + eps]) - self.signed_distance([uv[0], uv[1] - eps]);
        let len = (gx * gx + gy * gy).sqrt();
        if len > 1e-6 {
            [gx / len, gy / len]
        } else {
            let dx = uv[0] - self.geom[0];
            let dy = uv[1] - self.geom[1];
            let d = (dx * dx + dy * dy).sqrt().max(1e-6);
            [dx / d, dy / d]
        }
    }

    /// Evaluates `count` evenly spaced contour points around the perimeter in world UV coords.
    pub fn contour_points(self, count: usize) -> Vec<[f32; 2]> {
        let Some(kind) = self.kind() else {
            return Vec::new();
        };
        let n = count.max(8);
        let (p0, p1) = (self.geom[2].max(1e-4), self.geom[3].max(1e-4));
        let mut pts = Vec::with_capacity(n);
        for k in 0..n {
            let frac = k as f32 / n as f32;
            let local = match kind {
                SolidShapeKind::Circle => {
                    let a = frac * std::f32::consts::TAU;
                    [p0 * a.cos(), p0 * a.sin()]
                }
                SolidShapeKind::Rect => {
                    let (w, h) = (2.0 * p0, 2.0 * p1);
                    let d = frac * 2.0 * (w + h);
                    if d < w {
                        [-p0 + d, -p1]
                    } else if d < w + h {
                        [p0, -p1 + (d - w)]
                    } else if d < 2.0 * w + h {
                        [p0 - (d - w - h), p1]
                    } else {
                        [-p0, p1 - (d - 2.0 * w - h)]
                    }
                }
                SolidShapeKind::Capsule => {
                    let seg = 2.0 * p0;
                    let arc = std::f32::consts::PI * p1;
                    let d = frac * 2.0 * (seg + arc);
                    if d < seg {
                        [-p0 + d, -p1]
                    } else if d < seg + arc {
                        let a =
                            -std::f32::consts::FRAC_PI_2 + ((d - seg) / arc) * std::f32::consts::PI;
                        [p0 + p1 * a.cos(), p1 * a.sin()]
                    } else if d < 2.0 * seg + arc {
                        [p0 - (d - seg - arc), p1]
                    } else {
                        let a = std::f32::consts::FRAC_PI_2
                            + ((d - 2.0 * seg - arc) / arc) * std::f32::consts::PI;
                        [-p0 + p1 * a.cos(), p1 * a.sin()]
                    }
                }
                SolidShapeKind::Wedge => {
                    let l_s = (4.0 * p0 * p0 + p1 * p1).sqrt();
                    let l_b = 2.0 * p1;
                    let d = frac * (2.0 * l_s + l_b);
                    if d < l_s {
                        let t = d / l_s;
                        [-p0 + 2.0 * p0 * t, -p1 * t]
                    } else if d < l_s + l_b {
                        [p0, -p1 + (d - l_s)]
                    } else {
                        let t = (d - l_s - l_b) / l_s;
                        [p0 - 2.0 * p0 * t, p1 * (1.0 - t)]
                    }
                }
                SolidShapeKind::Airfoil => {
                    let half = n / 2;
                    let is_lower = k >= half;
                    let m = if is_lower { k - half } else { k };
                    let theta = (m as f32 + 0.5) / half.max(1) as f32 * std::f32::consts::PI;
                    let u = 0.5 * (1.0 - theta.cos());
                    let yt = (p1 / 0.10)
                        * (0.2969 * u.max(1e-6).sqrt() - 0.1260 * u - 0.3516 * u * u
                            + 0.2843 * u.powi(3)
                            - 0.1036 * u.powi(4));
                    let sgn = if is_lower { 1.0 } else { -1.0 };
                    [-p0 + 2.0 * p0 * u, sgn * yt]
                }
            };
            pts.push(self.local_to_world(local));
        }
        pts
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SolidUniform {
    pub vel_n: u32,
    pub tracer_n: u32,
    pub dt: f32,
    pub dx: f32,
    pub tau_land: f32,
    pub tau_drag: f32,
    pub shape_count: u32,
    pub moving_flag: u32,
    pub preview: ShapeGpu,
    pub shapes: [ShapeGpu; MAX_SOLID_SHAPES],
}

impl Default for SolidUniform {
    fn default() -> Self {
        Self {
            vel_n: 256,
            tracer_n: 512,
            dt: 1.0 / 120.0,
            dx: 1.0 / 256.0,
            tau_land: 0.08,
            tau_drag: DEFAULT_DRAG_TAU_SEC,
            shape_count: 0,
            moving_flag: 0,
            preview: ShapeGpu::none(),
            shapes: [ShapeGpu::none(); MAX_SOLID_SHAPES],
        }
    }
}

impl SolidUniform {
    pub fn from_shapes(
        vel_n: u32,
        tracer_n: u32,
        dt: f32,
        tau_land_sec: f32,
        shapes: &[ShapeGpu],
        preview: Option<ShapeGpu>,
    ) -> Self {
        assert!(
            shapes.len() <= MAX_SOLID_SHAPES,
            "shape count {} exceeds MAX_SOLID_SHAPES {}",
            shapes.len(),
            MAX_SOLID_SHAPES
        );
        let has_moving = shapes.iter().any(|s| {
            let v = s.velocity();
            v[0] * v[0] + v[1] * v[1] > 1e-6 || s.omega().abs() > 1e-4
        });
        let mut out = Self {
            vel_n,
            tracer_n,
            dt,
            dx: 1.0 / vel_n as f32,
            tau_land: tau_land_sec.clamp(0.02, 0.30),
            tau_drag: DEFAULT_DRAG_TAU_SEC,
            shape_count: shapes.len() as u32,
            moving_flag: u32::from(has_moving),
            preview: preview.unwrap_or_else(ShapeGpu::none),
            shapes: [ShapeGpu::none(); MAX_SOLID_SHAPES],
        };
        for (dst, &src) in out.shapes.iter_mut().zip(shapes.iter()) {
            *dst = src;
        }
        out
    }
}

pub struct SolidPipelines {
    pub advance_solid: wgpu::ComputePipeline,
    pub apply_drag: wgpu::ComputePipeline,
    pub cleanup_vel_fields: wgpu::ComputePipeline,
    pub cleanup_tracer: wgpu::ComputePipeline,
    pub bgs: [[wgpu::BindGroup; 2]; 2],
    pub f16: Option<SolidF16>,
}

pub struct SolidF16 {
    pub advance_solid: wgpu::ComputePipeline,
    pub apply_drag: wgpu::ComputePipeline,
    pub cleanup_vel_fields: wgpu::ComputePipeline,
    pub cleanup_tracer: wgpu::ComputePipeline,
    pub bgs: [[wgpu::BindGroup; 2]; 2],
}

impl SolidPipelines {
    pub fn new(
        device: &wgpu::Device,
        buffers: &FluidBuffers,
        solid_uniform_buf: &wgpu::Buffer,
    ) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("solid-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
            ],
        });

        let src = crate::fluid::tracer_f16::solid_shader(false);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("solid-shader"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("solid-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let advance_solid = make_compute(
            device,
            "advance-solid",
            &pl,
            &module,
            "advance_solid_fraction",
        );
        let apply_drag = make_compute(device, "apply-solid-drag", &pl, &module, "apply_solid_drag");
        let cleanup_vel_fields = make_compute(
            device,
            "cleanup-solid-vel",
            &pl,
            &module,
            "cleanup_inside_solid",
        );
        let cleanup_tracer = make_compute(
            device,
            "cleanup-solid-tracer",
            &pl,
            &module,
            "cleanup_tracer_solid",
        );

        let u_pair = [&buffers.u.a, &buffers.u.b];
        let v_pair = [&buffers.v.a, &buffers.v.b];
        let temp_pair = [&buffers.temperature.a, &buffers.temperature.b];
        let tracer_pair = [&buffers.tracer.a, &buffers.tracer.b];

        let bgs = std::array::from_fn(|vs| {
            std::array::from_fn(|ts| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("solid-bg"),
                    layout: &bgl,
                    entries: &[
                        buf_entry(0, solid_uniform_buf),
                        buf_entry(1, &buffers.solid_fraction),
                        buf_entry(2, u_pair[vs]),
                        buf_entry(3, v_pair[vs]),
                        buf_entry(4, &buffers.p),
                        buf_entry(5, temp_pair[vs]),
                        buf_entry(6, &buffers.omega),
                        buf_entry(7, tracer_pair[ts]),
                    ],
                })
            })
        });

        let f16 = if device.features().contains(wgpu::Features::SHADER_F16) {
            let src = crate::fluid::tracer_f16::solid_shader(true);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("solid-f16-shader"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let advance_solid = make_compute(
                device,
                "advance-solid-f16",
                &pl,
                &module,
                "advance_solid_fraction",
            );
            let apply_drag = make_compute(
                device,
                "apply-solid-drag-f16",
                &pl,
                &module,
                "apply_solid_drag",
            );
            let cleanup_vel_fields = make_compute(
                device,
                "cleanup-solid-vel-f16",
                &pl,
                &module,
                "cleanup_inside_solid",
            );
            let cleanup_tracer = make_compute(
                device,
                "cleanup-solid-tracer-f16",
                &pl,
                &module,
                "cleanup_tracer_solid",
            );
            let t16_pair = [&buffers.tracer_f16.a, &buffers.tracer_f16.b];
            let bgs = std::array::from_fn(|vs| {
                std::array::from_fn(|ts| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("solid-f16-bg"),
                        layout: &bgl,
                        entries: &[
                            buf_entry(0, solid_uniform_buf),
                            buf_entry(1, &buffers.solid_fraction),
                            buf_entry(2, u_pair[vs]),
                            buf_entry(3, v_pair[vs]),
                            buf_entry(4, &buffers.p),
                            buf_entry(5, temp_pair[vs]),
                            buf_entry(6, &buffers.omega),
                            buf_entry(7, t16_pair[ts]),
                        ],
                    })
                })
            });
            Some(SolidF16 {
                advance_solid,
                apply_drag,
                cleanup_vel_fields,
                cleanup_tracer,
                bgs,
            })
        } else {
            None
        };

        Self {
            advance_solid,
            apply_drag,
            cleanup_vel_fields,
            cleanup_tracer,
            bgs,
            f16,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solid_uniform_matches_wgsl_alignment() {
        assert_eq!(std::mem::size_of::<ShapeGpu>(), 48);
        assert_eq!(std::mem::size_of::<SolidUniform>(), 32 + 48 + 64 * 48);
    }

    #[test]
    fn shape_hit_test_matches_all_five_shapes_and_rotation() {
        let c = ShapeGpu::circle(0.5, 0.5, 0.1);
        assert!(c.contains([0.5, 0.5]) && c.contains([0.59, 0.5]) && !c.contains([0.62, 0.5]));

        let mut r = ShapeGpu::rect_from_corners([0.2, 0.3], [0.4, 0.6]);
        assert!(r.contains([0.3, 0.45]) && !r.contains([0.19, 0.45]));
        r.set_angle_deg(90.0);
        assert!((r.angle_deg() - 90.0).abs() < 1e-4);
        assert!(r.contains([0.42, 0.45]) && !r.contains([0.3, 0.58]));

        let cap = ShapeGpu::capsule([0.3, 0.5], [0.7, 0.5], 0.02);
        assert!(cap.contains([0.5, 0.51]) && !cap.contains([0.5, 0.54]));

        let w = ShapeGpu::wedge(0.5, 0.5, 0.10, 0.06, 0.0);
        assert!(w.contains([0.55, 0.50]) && !w.contains([0.38, 0.50]) && !w.contains([0.45, 0.55]));

        let af = ShapeGpu::airfoil(0.5, 0.5, 0.12, 0.025, 0.0);
        assert!(af.contains([0.48, 0.50]) && !af.contains([0.50, 0.55]));
    }
}
