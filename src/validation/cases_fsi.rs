//! Two-way FSI pinned-rotor validation: GPU torque vs independent readback pressure integral,
//! and unwrapped rotation driven by live flow.

use crate::config::{FIXED_DT, SimConfig};
use crate::fluid::GpuFluid;
use crate::fluid::fields::{GridDims, SourceUniform};
use crate::fluid::rigid_body::step_rigid_bodies;
use crate::fluid::solid::ShapeGpu;
use crate::presets::PresetId;
use crate::scene::SceneObjects;

use super::fields::{read_pressure, read_vec, wait};

pub const FSI_GRID: u32 = 64;
pub const FSI_FRAMES: u32 = 120;
pub const FSI_BALANCE_WINDOW: u32 = 30;
pub const FSI_SUBSTEPS: u32 = 2;
const FSI_CONTOUR_SAMPLES: usize = 128;

#[derive(Debug, Clone)]
pub struct HingeResult {
    pub n: u32,
    pub frames: u32,
    pub blade_idx: usize,
    pub dt_frame: f32,
    pub mean_omega: f64,
    pub omega_min: f64,
    pub omega_max: f64,
    pub final_torque_gpu: f64,
    pub readback_torque: f64,
    pub torque_rel_err: f64,
    pub total_angle_deg: f64,
}

fn sample_cell_bilerp(field: &[f32], n: usize, uv: [f32; 2]) -> f32 {
    let nf = n as f32;
    let gx = (uv[0] * nf - 0.5).clamp(0.0, nf - 1.0001);
    let gy = (uv[1] * nf - 0.5).clamp(0.0, nf - 1.0001);
    let i0 = gx.floor() as usize;
    let j0 = gy.floor() as usize;
    let i1 = (i0 + 1).min(n - 1);
    let j1 = (j0 + 1).min(n - 1);
    let fx = gx - i0 as f32;
    let fy = gy - j0 as f32;
    let a = field[j0 * n + i0] * (1.0 - fx) + field[j0 * n + i1] * fx;
    let b = field[j1 * n + i0] * (1.0 - fx) + field[j1 * n + i1] * fx;
    a * (1.0 - fy) + b * fy
}

fn readback_pressure_torque(shape: ShapeGpu, p_field: &[f32], solid: &[f32], n: usize) -> f64 {
    if shape.kind() != Some(crate::tool::SolidShapeKind::Rect) {
        return 0.0;
    }
    let p0 = shape.geom[2].max(1e-4);
    let p1 = shape.geom[3].max(1e-4);
    let w = 2.0 * p0;
    let h = 2.0 * p1;
    let perim = 2.0 * (w + h);
    let ds = perim / FSI_CONTOUR_SAMPLES as f32;
    let dx = 1.0 / n as f32;
    let probe_dist = 1.75 * dx;
    let (c, sn) = (shape.xform[0], shape.xform[1]);
    let mut torque = 0.0_f64;
    for k in 0..FSI_CONTOUR_SAMPLES {
        let frac = (k as f32 + 0.5) / FSI_CONTOUR_SAMPLES as f32;
        let mut d = frac * perim;
        let (lp, ln) = if d < w {
            ([-p0 + d, -p1], [0.0, -1.0])
        } else {
            d -= w;
            if d < h {
                ([p0, -p1 + d], [1.0, 0.0])
            } else {
                d -= h;
                if d < w {
                    ([p0 - d, p1], [0.0, 1.0])
                } else {
                    d -= w;
                    ([-p0, p1 - d], [-1.0, 0.0])
                }
            }
        };
        let r = [c * lp[0] - sn * lp[1], sn * lp[0] + c * lp[1]];
        let wn = [c * ln[0] - sn * ln[1], sn * ln[0] + c * ln[1]];
        let sp = [
            shape.geom[0] + r[0] + wn[0] * probe_dist,
            shape.geom[1] + r[1] + wn[1] * probe_dist,
        ];
        if sp[0] <= 0.5 * dx
            || sp[0] >= 1.0 - 0.5 * dx
            || sp[1] <= 0.5 * dx
            || sp[1] >= 1.0 - 0.5 * dx
        {
            continue;
        }
        if sample_cell_bilerp(solid, n, sp) >= 0.45 {
            continue;
        }
        let p_val = sample_cell_bilerp(p_field, n, sp);
        let df = [-p_val * wn[0] * ds, -p_val * wn[1] * ds];
        torque += f64::from(r[0] * df[1] - r[1] * df[0]);
    }
    torque
}

pub fn run_hinge_balance(device: &wgpu::Device, queue: &wgpu::Queue, n: u32) -> HingeResult {
    let dims = GridDims::new(n, n);
    let mut fluid = GpuFluid::new(device, dims);
    let mut sim = SimConfig::default();
    let mut scene = SceneObjects::default();

    let mut enc = device.create_command_encoder(&Default::default());
    PresetId::AutorotatingRotor
        .build()
        .apply(&mut sim, &mut fluid, &mut scene, &mut enc);
    queue.submit(std::iter::once(enc.finish()));
    wait(device);
    fluid.write_boundary_uniform(queue, None, None);

    let blade_idx = scene
        .shapes
        .iter()
        .position(|s| s.is_dynamic())
        .expect("AutorotatingRotor must have a pinned blade");
    let dt_frame = FIXED_DT * FSI_SUBSTEPS as f32;
    let dt64 = f64::from(dt_frame);
    let mut sim_time = 0.0_f32;
    let mut total_angle_deg = 0.0_f64;
    let mut readback_torque = 0.0_f64;
    let mut final_gpu_torque = 0.0_f64;

    struct Frame {
        omega_before: f64,
        omega_after: f64,
    }
    let mut frames = Vec::with_capacity(FSI_FRAMES as usize);
    for frame_idx in 0..FSI_FRAMES {
        fluid.write_solid_uniform(queue, FIXED_DT, 0.02, &scene.shapes, None);
        fluid.write_emitter_uniform_at(queue, FIXED_DT, sim_time, &scene.emitters);
        fluid.write_step_uniforms(
            queue,
            FIXED_DT,
            sim.vorticity,
            sim.buoyancy,
            sim.temp_relax,
            SourceUniform::default(),
        );
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..FSI_SUBSTEPS {
            fluid.encode_step(&mut enc, sim.vorticity, sim.buoyancy, false);
        }
        fluid.schedule_stats_copy(&mut enc);
        queue.submit(std::iter::once(enc.finish()));
        fluid.begin_stats_map();
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        fluid.poll_stats(device);

        let torque = fluid
            .cached_solid_force(blade_idx)
            .map(|f| f64::from(f.torque))
            .unwrap_or(0.0);
        if frame_idx + 1 == FSI_FRAMES {
            final_gpu_torque = torque;
            let p = read_pressure(device, queue, &fluid);
            let solid: Vec<f32> = read_vec(
                device,
                queue,
                &fluid.buffers.solid_fraction,
                dims.vel_cells(),
            );
            readback_torque =
                readback_pressure_torque(scene.shapes[blade_idx], &p, &solid, n as usize);
        }
        let omega_before = f64::from(scene.shapes[blade_idx].omega());
        step_rigid_bodies(
            &mut scene.shapes,
            fluid.cached_solid_forces(),
            dt_frame,
            None,
        );
        let omega_after = f64::from(scene.shapes[blade_idx].omega());
        total_angle_deg += omega_after * dt64 * 180.0 / std::f64::consts::PI;
        frames.push(Frame {
            omega_before,
            omega_after,
        });
        sim_time += dt_frame;
    }

    let window = &frames[frames.len() - FSI_BALANCE_WINDOW as usize..];
    let mean_omega = window
        .iter()
        .map(|f| 0.5 * (f.omega_before + f.omega_after))
        .sum::<f64>()
        / window.len() as f64;
    let omega_min = window
        .iter()
        .map(|f| f.omega_after)
        .fold(f64::INFINITY, f64::min);
    let omega_max = window
        .iter()
        .map(|f| f.omega_after)
        .fold(f64::NEG_INFINITY, f64::max);
    let torque_rel_err = (final_gpu_torque - readback_torque).abs()
        / final_gpu_torque.abs().max(readback_torque.abs()).max(1e-6);

    HingeResult {
        n,
        frames: FSI_FRAMES,
        blade_idx,
        dt_frame,
        mean_omega,
        omega_min,
        omega_max,
        final_torque_gpu: final_gpu_torque,
        readback_torque,
        torque_rel_err,
        total_angle_deg,
    }
}
