use crate::fluid::forces::SolidForceGpu;
use crate::fluid::solid::{ShapeGpu, SolidMotion};

/// Contour samples per rigid shape for contact detection.
pub const CONTOUR_SAMPLES: usize = 24;
/// Minimum gap kept between movable solids and the chamber walls (normalized domain units).
pub const WALL_MARGIN: f32 = 0.012;
/// Normal restitution coefficient used by solid-wall and solid-solid contacts.
pub const CONTACT_RESTITUTION: f32 = 0.58;
/// Linear velocity damping rate in solver units (1/s).
pub const LINEAR_DAMP_RATE: f32 = 0.16;
/// Angular velocity damping rate in solver units (1/s).
pub const ANGULAR_DAMP_RATE: f32 = 0.30;
/// Acceleration caps applied before rigid-body integration (solver units).
pub const MAX_LIN_ACCEL: f32 = 240.0;
pub const MAX_ANG_ACCEL: f32 = 480.0;
/// Sequential impulse solver iterations per contact resolution pass.
pub const CONTACT_ITERS: usize = 3;
// Minimum solid half-extent is 0.008 (thickness 0.016); keep per-substep travel below half of it.
const SWEEP_MAX_TRAVEL: f32 = 0.008;

fn sweep_step_limit(
    shapes: &[ShapeGpu],
    forces: &[SolidForceGpu],
    dragged_idx: Option<usize>,
) -> f32 {
    let mut limit = f32::INFINITY;
    for (i, shape) in shapes.iter().enumerate() {
        let motion = shape.motion();
        if motion == SolidMotion::Fixed || dragged_idx == Some(i) {
            continue;
        }
        let f = forces[i];
        let inv_i = 1.0 / shape.moment_of_inertia();
        let alpha = (f.torque * inv_i).abs().clamp(0.0, MAX_ANG_ACCEL);
        let w = shape.omega().abs();
        let r = shape.bounding_radius();
        let wr = w * r;
        let angular_h =
            2.0 * SWEEP_MAX_TRAVEL / (wr + (wr * wr + 4.0 * alpha * r * SWEEP_MAX_TRAVEL).sqrt());
        limit = limit.min(angular_h);

        if motion == SolidMotion::Free {
            let inv_m = 1.0 / shape.mass();
            let a = ((f.fx * inv_m).powi(2) + (f.fy * inv_m).powi(2))
                .sqrt()
                .clamp(0.0, MAX_LIN_ACCEL);
            let v = (shape.velocity()[0].powi(2) + shape.velocity()[1].powi(2)).sqrt();
            let linear_h =
                2.0 * SWEEP_MAX_TRAVEL / (v + (v * v + 4.0 * a * SWEEP_MAX_TRAVEL).sqrt());
            limit = limit.min(linear_h);
        }
    }
    limit
}

fn integrate_bodies(
    shapes: &mut [ShapeGpu],
    forces: &[SolidForceGpu],
    dt: f32,
    dragged_idx: Option<usize>,
) {
    let lin_damp = (-LINEAR_DAMP_RATE * dt).exp();
    let ang_damp = (-ANGULAR_DAMP_RATE * dt).exp();
    // Use the raw GPU force directly for every mode: compressible p is normalized by rho0*c0^2
    // and velocity/time by c0 and L/c0, so raw_force / (rho_rel * area) is already the
    // acoustic-time acceleration (F = m a in solver units). UI aero readouts multiply the same
    // raw force by physical unit scales only.
    for (i, shape) in shapes.iter_mut().enumerate() {
        let motion = shape.motion();
        if motion == SolidMotion::Fixed {
            continue;
        }
        if dragged_idx == Some(i) {
            shape.set_omega(0.0);
            continue;
        }
        let f = forces[i];
        let inv_m = 1.0 / shape.mass();
        let inv_i = 1.0 / shape.moment_of_inertia();

        let alpha = (f.torque * inv_i).clamp(-MAX_ANG_ACCEL, MAX_ANG_ACCEL);
        let omega = (shape.omega() + alpha * dt) * ang_damp;
        shape.set_omega(omega);

        let cur_rad = shape.angle_deg().to_radians();
        let next_rad = cur_rad + omega * dt;
        shape.set_angle_deg(next_rad.to_degrees());

        if motion == SolidMotion::Free {
            let ax = (f.fx * inv_m).clamp(-MAX_LIN_ACCEL, MAX_LIN_ACCEL);
            let ay = (f.fy * inv_m).clamp(-MAX_LIN_ACCEL, MAX_LIN_ACCEL);
            let v = shape.velocity();
            let next_v = [(v[0] + ax * dt) * lin_damp, (v[1] + ay * dt) * lin_damp];
            shape.set_velocity(next_v);
            let c = shape.center();
            shape.set_center([c[0] + next_v[0] * dt, c[1] + next_v[1] * dt]);
        } else {
            shape.set_velocity([0.0, 0.0]);
        }
    }
}

fn resolve_contacts(shapes: &mut [ShapeGpu], dragged_idx: Option<usize>) {
    for _ in 0..CONTACT_ITERS {
        for (i, shape) in shapes.iter_mut().enumerate() {
            if shape.is_dynamic() && dragged_idx != Some(i) {
                resolve_wall_contacts(shape);
            }
        }
        let n = shapes.len();
        for i in 0..n {
            for j in (i + 1)..n {
                let dyn_i = shapes[i].is_dynamic() && dragged_idx != Some(i);
                let dyn_j = shapes[j].is_dynamic() && dragged_idx != Some(j);
                if !dyn_i && !dyn_j {
                    continue;
                }
                let ci = shapes[i].center();
                let cj = shapes[j].center();
                let dx = ci[0] - cj[0];
                let dy = ci[1] - cj[1];
                let r_sum = shapes[i].bounding_radius() + shapes[j].bounding_radius() + 0.01;
                if dx * dx + dy * dy > r_sum * r_sum {
                    continue;
                }
                let (head, tail) = shapes.split_at_mut(j);
                resolve_pair_contact(&mut head[i], &mut tail[0], dyn_i, dyn_j);
            }
        }
    }
}

/// Advances all `Pinned` and `Free` rigid-body obstacles using GPU-integrated aerodynamic
/// forces/torques and resolves wall & inter-obstacle contacts via exact CPU SDF sampling.
/// Motion is sub-stepped by actual acceleration/speed so fast or thin bodies cannot tunnel.
pub fn step_rigid_bodies(
    shapes: &mut [ShapeGpu],
    forces: &[SolidForceGpu],
    dt: f32,
    dragged_idx: Option<usize>,
) {
    if dt <= 1e-6 || !shapes.iter().any(|s| s.is_dynamic()) {
        return;
    }
    let mut remaining = dt;
    while remaining > 1e-6 {
        let h = remaining.min(sweep_step_limit(shapes, forces, dragged_idx));
        debug_assert!(h > 0.0 && h.is_finite());
        integrate_bodies(shapes, forces, h, dragged_idx);
        resolve_contacts(shapes, dragged_idx);
        remaining -= h;
    }
}

fn inv_inertia_props(s: ShapeGpu, movable: bool) -> (f32, f32) {
    if !movable {
        return (0.0, 0.0);
    }
    match s.motion() {
        SolidMotion::Fixed => (0.0, 0.0),
        SolidMotion::Pinned => (0.0, 1.0 / s.moment_of_inertia()),
        SolidMotion::Free => (1.0 / s.mass(), 1.0 / s.moment_of_inertia()),
    }
}

fn point_vel(s: ShapeGpu, pt: [f32; 2]) -> [f32; 2] {
    let c = s.center();
    let v = s.velocity();
    let w = s.omega();
    let rx = pt[0] - c[0];
    let ry = pt[1] - c[1];
    [v[0] - w * ry, v[1] + w * rx]
}

fn resolve_wall_contacts(s: &mut ShapeGpu) {
    let pts = s.contour_points(CONTOUR_SAMPLES);
    if pts.is_empty() {
        return;
    }
    type WallSpec = ([f32; 2], fn([f32; 2]) -> f32);
    let walls: [WallSpec; 4] = [
        ([1.0, 0.0], |p| WALL_MARGIN - p[0]),
        ([-1.0, 0.0], |p| p[0] - (1.0 - WALL_MARGIN)),
        ([0.0, 1.0], |p| WALL_MARGIN - p[1]),
        ([0.0, -1.0], |p| p[1] - (1.0 - WALL_MARGIN)),
    ];
    let (inv_m, inv_i) = inv_inertia_props(*s, true);

    for (n, pen_fn) in walls {
        let mut best_pen = 0.0_f32;
        let mut best_pt = s.center();
        for &pt in &pts {
            let pen = pen_fn(pt);
            if pen > best_pen {
                best_pen = pen;
                best_pt = pt;
            }
        }
        if best_pen <= 0.0 {
            continue;
        }
        let c = s.center();
        let rx = best_pt[0] - c[0];
        let ry = best_pt[1] - c[1];
        let rn = rx * n[1] - ry * n[0];

        if inv_m > 0.0 {
            s.set_center([c[0] + n[0] * best_pen, c[1] + n[1] * best_pen]);
        } else if inv_i > 0.0 && rn.abs() > 1e-4 {
            let dtheta = (best_pen / rn).clamp(-0.22, 0.22);
            s.set_angle_deg((s.angle_deg().to_radians() + dtheta).to_degrees());
        }

        let vp = point_vel(*s, best_pt);
        let vn = vp[0] * n[0] + vp[1] * n[1];
        if vn < 0.0 {
            let denom = inv_m + rn * rn * inv_i;
            if denom > 1e-9 {
                let imp = -(1.0 + CONTACT_RESTITUTION) * vn / denom;
                if inv_m > 0.0 {
                    let v = s.velocity();
                    s.set_velocity([v[0] + imp * inv_m * n[0], v[1] + imp * inv_m * n[1]]);
                }
                s.set_omega(s.omega() + imp * inv_i * rn);
            }
        }
    }
}

fn resolve_pair_contact(a: &mut ShapeGpu, b: &mut ShapeGpu, dyn_a: bool, dyn_b: bool) {
    let pts_a = a.contour_points(CONTOUR_SAMPLES);
    let pts_b = b.contour_points(CONTOUR_SAMPLES);

    let mut best_pen = 0.0_f32;
    let mut best_pt = [0.5, 0.5];
    let mut best_n = [1.0, 0.0]; // unit normal pointing from B toward A

    for &pt in &pts_a {
        let d = b.signed_distance(pt);
        if d < 0.0 && -d > best_pen {
            best_pen = -d;
            best_pt = pt;
            best_n = b.sdf_normal(pt);
        }
    }
    for &pt in &pts_b {
        let d = a.signed_distance(pt);
        if d < 0.0 && -d > best_pen {
            best_pen = -d;
            best_pt = pt;
            let na = a.sdf_normal(pt);
            best_n = [-na[0], -na[1]];
        }
    }

    if best_pen <= 1e-5 {
        return;
    }

    let (inv_ma, inv_ia) = inv_inertia_props(*a, dyn_a);
    let (inv_mb, inv_ib) = inv_inertia_props(*b, dyn_b);
    let ca = a.center();
    let cb = b.center();
    let ra = [best_pt[0] - ca[0], best_pt[1] - ca[1]];
    let rb = [best_pt[0] - cb[0], best_pt[1] - cb[1]];
    let rna = ra[0] * best_n[1] - ra[1] * best_n[0];
    let rnb = rb[0] * best_n[1] - rb[1] * best_n[0];

    // Positional / angular separation so Pinned blades stop flush against walls and Free bodies never sink.
    let inv_m_sum = inv_ma + inv_mb;
    let sep = best_pen * 0.85;
    if inv_m_sum > 1e-9 {
        let fa = inv_ma / inv_m_sum;
        let fb = inv_mb / inv_m_sum;
        if inv_ma > 0.0 {
            a.set_center([ca[0] + best_n[0] * sep * fa, ca[1] + best_n[1] * sep * fa]);
        }
        if inv_mb > 0.0 {
            b.set_center([cb[0] - best_n[0] * sep * fb, cb[1] - best_n[1] * sep * fb]);
        }
    } else {
        let ang_denom = rna * rna * inv_ia + rnb * rnb * inv_ib;
        if ang_denom > 1e-9 {
            if inv_ia > 0.0 {
                let dtheta_a = (sep * rna * inv_ia / ang_denom).clamp(-0.22, 0.22);
                a.set_angle_deg((a.angle_deg().to_radians() + dtheta_a).to_degrees());
            }
            if inv_ib > 0.0 {
                let dtheta_b = (-sep * rnb * inv_ib / ang_denom).clamp(-0.22, 0.22);
                b.set_angle_deg((b.angle_deg().to_radians() + dtheta_b).to_degrees());
            }
        }
    }

    // Standard 2D rigid-body restitution impulse along contact normal.
    let va = point_vel(*a, best_pt);
    let vb = point_vel(*b, best_pt);
    let vn = (va[0] - vb[0]) * best_n[0] + (va[1] - vb[1]) * best_n[1];
    if vn < 0.0 {
        let denom = inv_ma + inv_mb + rna * rna * inv_ia + rnb * rnb * inv_ib;
        if denom > 1e-9 {
            let imp = -(1.0 + CONTACT_RESTITUTION) * vn / denom;
            if inv_ma > 0.0 {
                let v = a.velocity();
                a.set_velocity([
                    v[0] + imp * inv_ma * best_n[0],
                    v[1] + imp * inv_ma * best_n[1],
                ]);
            }
            if inv_ia > 0.0 {
                a.set_omega(a.omega() + imp * inv_ia * rna);
            }
            if inv_mb > 0.0 {
                let v = b.velocity();
                b.set_velocity([
                    v[0] - imp * inv_mb * best_n[0],
                    v[1] - imp * inv_mb * best_n[1],
                ]);
            }
            if inv_ib > 0.0 {
                b.set_omega(b.omega() - imp * inv_ib * rnb);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{FIXED_DT, MAX_SUBSTEPS, SimConfig, SolverMode};
    use crate::fluid::GpuFluid;
    use crate::fluid::boundary::BoundaryConfig;
    use crate::fluid::fields::{GridDims, SourceUniform};
    use crate::history::UndoHistory;
    use crate::presets::PresetId;
    use crate::scene::SceneObjects;
    use crate::test_support::create_headless_device;

    #[test]
    fn free_body_translation_and_spin_match_force_mass_and_inertia() {
        let mut body = ShapeGpu::circle(0.50, 0.50, 0.05);
        body.set_motion(SolidMotion::Free);
        body.set_density_ratio(2.5);
        let mass = body.mass();
        let inertia = body.moment_of_inertia();
        let force = SolidForceGpu {
            fx: 0.08,
            fy: -0.05,
            torque: 0.002,
            ref_len: 0.10,
        };
        let dt = 0.02_f32;
        let mut shapes = [body];
        step_rigid_bodies(&mut shapes, &[force], dt, None);
        let lin_damp = (-LINEAR_DAMP_RATE * dt).exp();
        let ang_damp = (-ANGULAR_DAMP_RATE * dt).exp();
        let expected_vx = (force.fx / mass) * dt * lin_damp;
        let expected_vy = (force.fy / mass) * dt * lin_damp;
        let expected_omega = (force.torque / inertia) * dt * ang_damp;
        let v = shapes[0].velocity();
        let omega = shapes[0].omega();
        assert!(
            (v[0] - expected_vx).abs() < 1e-4,
            "vx={} expected={expected_vx}",
            v[0]
        );
        assert!(
            (v[1] - expected_vy).abs() < 1e-4,
            "vy={} expected={expected_vy}",
            v[1]
        );
        assert!(
            (omega - expected_omega).abs() < 1e-3,
            "omega={omega} expected={expected_omega}"
        );
    }

    #[test]
    fn pinned_blade_spins_under_torque_and_bounces_off_fixed_wall_without_penetration() {
        let mut blade = ShapeGpu::rect_rotated(0.50, 0.50, 0.14, 0.018, 0.0);
        blade.set_motion(SolidMotion::Pinned);
        blade.set_density_ratio(4.0);
        let wall = ShapeGpu::rect_from_corners([0.55, 0.57], [0.75, 0.72]);
        let mut shapes = vec![blade, wall];

        let mut saw_bounce = false;
        let mut min_signed_dist = f32::INFINITY;
        let mut max_angle = 0.0_f32;
        for step in 0..90 {
            // Drive clockwise into the lower-right fixed wall for first 35 steps, then coast.
            let tau = if step < 35 { 0.018 } else { 0.0 };
            let forces = [
                SolidForceGpu {
                    fx: 0.0,
                    fy: 0.0,
                    torque: tau,
                    ref_len: 0.28,
                },
                SolidForceGpu::default(),
            ];
            let prev_w = shapes[0].omega();
            step_rigid_bodies(&mut shapes, &forces, 1.0 / 60.0, None);
            let cur_w = shapes[0].omega();
            if prev_w > 0.2 && cur_w < -0.05 {
                saw_bounce = true;
            }
            max_angle = max_angle.max(shapes[0].angle_deg());

            // Centroid of a Pinned rotor must never drift.
            let c = shapes[0].center();
            assert!(
                (c[0] - 0.50).abs() < 1e-6 && (c[1] - 0.50).abs() < 1e-6,
                "pinned centroid drifted: {c:?}"
            );
            for pt in shapes[0].contour_points(CONTOUR_SAMPLES) {
                min_signed_dist = min_signed_dist.min(shapes[1].signed_distance(pt));
            }
        }
        assert!(
            max_angle > 8.0,
            "pinned blade should rotate under torque before impact: max_angle={max_angle:.2}"
        );
        assert!(
            saw_bounce,
            "pinned blade must bounce off adjacent fixed wall instead of passing through"
        );
        assert!(
            min_signed_dist > -0.015,
            "pinned blade penetrated fixed wall too deeply: min_sdf={min_signed_dist:.4}"
        );
    }

    #[test]
    fn free_body_accelerates_and_bounces_off_fixed_obstacle_and_walls() {
        let mut ball = ShapeGpu::circle(0.30, 0.50, 0.055);
        ball.set_motion(SolidMotion::Free);
        ball.set_density_ratio(4.0);
        let pillar = ShapeGpu::rect_from_corners([0.52, 0.35], [0.64, 0.65]);
        let mut shapes = vec![ball, pillar];

        let mut hit_pillar = false;
        let mut min_dist = f32::INFINITY;
        for step in 0..80 {
            let fx = if step < 25 { 0.35 } else { 0.0 };
            let forces = [
                SolidForceGpu {
                    fx,
                    fy: 0.0,
                    torque: 0.0,
                    ref_len: 0.11,
                },
                SolidForceGpu::default(),
            ];
            let prev_vx = shapes[0].velocity()[0];
            step_rigid_bodies(&mut shapes, &forces, 1.0 / 60.0, None);
            if prev_vx > 0.2 && shapes[0].velocity()[0] < -0.05 {
                hit_pillar = true;
            }
            for pt in shapes[0].contour_points(CONTOUR_SAMPLES) {
                min_dist = min_dist.min(shapes[1].signed_distance(pt));
            }
            let c = shapes[0].center();
            assert!(c[0] > 0.01 && c[0] < 0.99 && c[1] > 0.01 && c[1] < 0.99);
        }
        assert!(hit_pillar, "free ball must rebound off fixed pillar");
        assert!(
            min_dist > -0.012,
            "free ball penetrated fixed pillar: min_dist={min_dist:.4}"
        );
    }

    #[test]
    fn dragged_rigid_body_freezes_spin_and_ignores_forces() {
        let mut body = ShapeGpu::circle(0.4, 0.5, 0.05);
        body.set_motion(SolidMotion::Free);
        body.set_velocity([0.2, 0.0]);
        body.set_omega(5.0);
        let mut shapes = [body];
        let forces = [SolidForceGpu {
            fx: 0.5,
            fy: -0.2,
            torque: 0.4,
            ref_len: 0.1,
        }];
        let c0 = shapes[0].center();
        step_rigid_bodies(&mut shapes, &forces, 1.0 / 60.0, Some(0));
        assert_eq!(shapes[0].center(), c0);
        assert_eq!(shapes[0].omega(), 0.0);
        assert_eq!(shapes[0].velocity(), [0.2, 0.0]);
    }

    #[test]
    fn free_body_uses_full_max_substep_dt_without_truncation() {
        let mut body = ShapeGpu::circle(0.30, 0.50, 0.04);
        body.set_motion(SolidMotion::Free);
        body.set_velocity([3.0, 0.0]);
        let mut shapes = [body];
        let forces = [SolidForceGpu::default()];
        let dt = FIXED_DT * MAX_SUBSTEPS as f32;
        let start_x = shapes[0].center()[0];
        step_rigid_bodies(&mut shapes, &forces, dt, None);
        let disp = shapes[0].center()[0] - start_x;
        let expected = 3.0 * (1.0 - (-LINEAR_DAMP_RATE * dt).exp()) / LINEAR_DAMP_RATE;
        assert!(
            (disp - expected).abs() < 1e-3,
            "full dt displacement should match damped travel: got={disp:.4} expected={expected:.4}"
        );
        assert!(
            disp > 0.19,
            "rigid dt must not be silently truncated to 0.05 s: disp={disp:.4}"
        );
    }

    #[test]
    fn free_body_cannot_tunnel_through_thin_wall_at_max_substep_dt() {
        let mut ball = ShapeGpu::circle(0.48, 0.50, 0.03);
        ball.set_motion(SolidMotion::Free);
        ball.set_velocity([3.5, 0.0]);
        let wall = ShapeGpu::rect_rotated(0.58, 0.50, 0.008, 0.30, 0.0);
        let mut shapes = [ball, wall];
        let forces = [SolidForceGpu::default(); 2];
        let dt = FIXED_DT * MAX_SUBSTEPS as f32;

        step_rigid_bodies(&mut shapes, &forces, dt, None);

        let end = shapes[0].center();
        let vx = shapes[0].velocity()[0];
        assert!(
            end[0] < 0.55 && vx < -0.5,
            "fast free body must hit and rebound off thin wall instead of tunneling: x={:.4} vx={:.4}",
            end[0],
            vx
        );
    }

    #[test]
    fn free_pair_collision_transfers_momentum_and_keeps_bodies_separated() {
        let mut a = ShapeGpu::circle(0.35, 0.50, 0.05);
        a.set_motion(SolidMotion::Free);
        a.set_velocity([1.2, 0.0]);
        let mut b = ShapeGpu::circle(0.55, 0.50, 0.05);
        b.set_motion(SolidMotion::Free);
        let mut shapes = vec![a, b];

        let forces = [SolidForceGpu::default(); 2];
        let mut min_gap = f32::INFINITY;
        let mut peak_vx_b = 0.0_f32;
        for _ in 0..20 {
            step_rigid_bodies(&mut shapes, &forces, 1.0 / 60.0, None);
            peak_vx_b = peak_vx_b.max(shapes[1].velocity()[0]);
            let ca = shapes[0].center();
            let cb = shapes[1].center();
            let dist = ((ca[0] - cb[0]).powi(2) + (ca[1] - cb[1]).powi(2)).sqrt();
            min_gap = min_gap.min(dist - 0.10);
        }
        assert!(
            peak_vx_b > 0.65 && shapes[1].velocity()[0] > 0.35,
            "impacted free body B must gain rightward momentum: peak_vx_b={peak_vx_b:.3}, end_vx_b={:.3}",
            shapes[1].velocity()[0]
        );
        assert!(
            min_gap > -0.010,
            "colliding free bodies overlapped excessively: min_gap={min_gap:.4}"
        );
    }

    #[test]
    fn pinned_pinned_and_pinned_free_contacts_exchange_motion_without_overlap() {
        // Pinned-pinned: two perpendicular blades overlap; contact rotates both about their pins.
        let mut bar = ShapeGpu::rect_rotated(0.50, 0.50, 0.12, 0.02, 0.0);
        bar.set_motion(SolidMotion::Pinned);
        let mut post = ShapeGpu::rect_rotated(0.50, 0.53, 0.02, 0.10, 0.0);
        post.set_motion(SolidMotion::Pinned);
        let bar_angle0 = bar.angle_deg();
        let post_angle0 = post.angle_deg();
        resolve_pair_contact(&mut bar, &mut post, true, true);
        assert!(
            bar.angle_deg().is_finite()
                && post.angle_deg().is_finite()
                && ((bar.angle_deg() - bar_angle0).abs() > 1e-3
                    || (post.angle_deg() - post_angle0).abs() > 1e-3),
            "pinned-pinned contact must produce angular separation/response: bar={} post={}",
            bar.angle_deg(),
            post.angle_deg()
        );
        assert_eq!(bar.center(), [0.50, 0.50], "pinned pin must stay fixed");
        assert_eq!(post.center(), [0.50, 0.53], "pinned pin must stay fixed");

        // Pinned-free: free circle moving into a pinned bar bounces off while spinning the bar.
        let mut pinned = ShapeGpu::rect_rotated(0.50, 0.50, 0.02, 0.10, 0.0);
        pinned.set_motion(SolidMotion::Pinned);
        let mut free = ShapeGpu::circle(0.545, 0.52, 0.05);
        free.set_motion(SolidMotion::Free);
        free.set_velocity([-0.4, 0.0]);
        let free_x0 = free.center()[0];
        resolve_pair_contact(&mut pinned, &mut free, true, true);
        assert_eq!(
            pinned.center(),
            [0.50, 0.50],
            "pinned bar pin must stay fixed"
        );
        assert!(
            free.center()[0] > free_x0,
            "free body must separate from pinned bar: x0={free_x0}, x={}",
            free.center()[0]
        );
        assert!(
            free.velocity()[0] > 0.0,
            "free body moving into pinned bar must rebound: vx={}",
            free.velocity()[0]
        );
        assert!(
            pinned.omega().abs() > 1e-4,
            "pinned bar must receive angular impulse from free body"
        );
        let gap = pinned.signed_distance(free.center()) - 0.05;
        assert!(
            gap > -0.03,
            "pinned-free overlap must stay bounded: gap={gap:.4}"
        );
    }

    #[test]
    fn dynamic_rigid_body_poses_do_not_pollute_undo_history() {
        let mut blade = ShapeGpu::rect_rotated(0.50, 0.50, 0.12, 0.02, 0.0);
        blade.set_motion(SolidMotion::Pinned);
        let mut scene = SceneObjects {
            shapes: vec![blade],
            ..Default::default()
        };
        let mut history = UndoHistory::default();
        assert!(history.commit_if_changed(&scene));

        let forces = [SolidForceGpu {
            fx: 0.0,
            fy: 0.0,
            torque: 0.012,
            ref_len: 0.24,
        }];
        for _ in 0..15 {
            step_rigid_bodies(&mut scene.shapes, &forces, 1.0 / 60.0, None);
            history.sync_dynamic_poses(&scene);
            assert!(
                !history.commit_if_changed(&scene),
                "autonomous rotor spin must not push redundant undo snapshots"
            );
        }
        assert!(scene.shapes[0].angle_deg().abs() > 2.0);
    }

    #[test]
    fn gpu_two_way_fsi_autorotating_rotor_spins_up_from_rest() {
        let (device, queue) = create_headless_device();
        let dims = GridDims::new(64, 64);
        let mut fluid = GpuFluid::new(&device, dims);
        let mut sim = SimConfig::default();
        let mut scene = SceneObjects::default();

        let mut enc = device.create_command_encoder(&Default::default());
        PresetId::AutorotatingRotor
            .build()
            .apply(&mut sim, &mut fluid, &mut scene, &mut enc);
        queue.submit(std::iter::once(enc.finish()));
        fluid.write_boundary_uniform(&queue, None, None);
        fluid.write_emitter_uniform(&queue, FIXED_DT, &scene.emitters);
        fluid.write_step_uniforms(
            &queue,
            FIXED_DT,
            sim.vorticity,
            0.0,
            0.0,
            SourceUniform::default(),
        );

        let init_angle = scene.shapes[1].angle_deg();
        let init_center = scene.shapes[1].center();
        let mut peak_omega = 0.0_f32;
        for _ in 0..60 {
            fluid.write_solid_uniform(&queue, 0.02, &scene.shapes, None);
            let mut enc = device.create_command_encoder(&Default::default());
            for _ in 0..2 {
                fluid.encode_step(&mut enc, sim.vorticity, 0.0, false);
            }
            fluid.schedule_stats_copy(&mut enc);
            queue.submit(std::iter::once(enc.finish()));
            fluid.begin_stats_map();
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            fluid.poll_stats(&device);

            step_rigid_bodies(
                &mut scene.shapes,
                fluid.take_solid_forces(),
                FIXED_DT * 2.0,
                None,
            );
            peak_omega = peak_omega.max(scene.shapes[1].omega().abs());
        }

        let end_angle = scene.shapes[1].angle_deg();
        let end_center = scene.shapes[1].center();
        let st = fluid.cached_stats();
        assert!(
            st.max_speed.is_finite() && st.max_pressure.is_finite(),
            "fluid stats went non-finite during two-way FSI: {st:?}"
        );
        assert!(
            (end_center[0] - init_center[0]).abs() < 1e-6
                && (end_center[1] - init_center[1]).abs() < 1e-6,
            "pinned rotor hub must remain fixed"
        );
        assert!(
            peak_omega > 0.35 && (end_angle - init_angle).abs() > 8.0,
            "AutorotatingRotor must spin up cleanly from live GPU flow: peak_omega={peak_omega:.3} rad/s, d_angle={:.1} deg",
            end_angle - init_angle
        );
    }

    #[test]
    fn gpu_free_body_supersonic_blast_launches_block_rightward() {
        let (device, queue) = create_headless_device();
        let dims = GridDims::new(64, 64);
        let mut fluid = GpuFluid::new(&device, dims);
        fluid.solver_mode = SolverMode::Compressible;
        fluid.boundary = BoundaryConfig::open_muzzle();
        fluid.write_boundary_uniform(&queue, None, None);

        let mut block = ShapeGpu::rect_rotated(0.50, 0.50, 0.055, 0.055, 0.0);
        block.set_motion(SolidMotion::Free);
        block.set_density_ratio(2.5);
        let mut scene = SceneObjects {
            boundary: fluid.boundary.clone(),
            shapes: vec![block],
            ..Default::default()
        };

        let init_x = scene.shapes[0].center()[0];
        let step_dt = fluid.step_dt();
        let mut peak_vx = 0.0_f32;
        for frame in 0..36 {
            let src = if frame < 5 {
                SourceUniform {
                    pos_uv: [0.34, 0.50],
                    prev_uv: [0.34, 0.50],
                    radius_uv: 0.07,
                    strength: 12.0,
                    mode: 4, // Heat / Blast
                    dt: step_dt,
                    ..Default::default()
                }
            } else {
                SourceUniform::default()
            };
            fluid.write_solid_uniform(&queue, 1e-4, &scene.shapes, None);
            fluid.write_step_uniforms(&queue, step_dt, 0.0, 0.0, 0.0, src);
            let mut enc = device.create_command_encoder(&Default::default());
            fluid.encode_step(&mut enc, 0.0, 0.0, frame < 5);
            fluid.schedule_stats_copy(&mut enc);
            queue.submit(std::iter::once(enc.finish()));
            fluid.begin_stats_map();
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            fluid.poll_stats(&device);

            step_rigid_bodies(&mut scene.shapes, fluid.take_solid_forces(), step_dt, None);
            peak_vx = peak_vx.max(scene.shapes[0].velocity()[0]);
        }

        let end_x = scene.shapes[0].center()[0];
        let vx = scene.shapes[0].velocity()[0];
        assert!(
            end_x.is_finite() && vx.is_finite(),
            "free block state must remain finite after supersonic blast"
        );
        assert!(
            end_x > init_x + 0.01 && peak_vx > 0.10,
            "supersonic blast wave must forcefully launch Free block rightward: dx={:.4}, peak_vx={peak_vx:.3}, end_vx={vx:.3}",
            end_x - init_x,
        );
    }
}
