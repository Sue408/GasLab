//! Two-way FSI pinned-rotor torque-balance validation case.

use crate::config::{FIXED_DT, SimConfig};
use crate::fluid::GpuFluid;
use crate::fluid::fields::{GridDims, SourceUniform};
use crate::fluid::rigid_body::{ANGULAR_DAMP_RATE, step_rigid_bodies};
use crate::presets::PresetId;
use crate::scene::SceneObjects;

use super::fields::wait;

pub const FSI_GRID: u32 = 64;
pub const FSI_FRAMES: u32 = 120;
pub const FSI_BALANCE_WINDOW: u32 = 30;
pub const FSI_SUBSTEPS: u32 = 2;

#[derive(Debug, Clone)]
pub struct HingeResult {
    pub n: u32,
    pub frames: u32,
    pub blade_idx: usize,
    pub dt_frame: f32,
    pub mean_omega: f64,
    pub omega_min: f64,
    pub omega_max: f64,
    pub mean_torque_gpu: f64,
    pub mean_required_torque: f64,
    pub torque_rel_err: f64,
    pub total_angle_deg: f64,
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
    let init_angle = f64::from(scene.shapes[blade_idx].angle_deg());
    let inertia = f64::from(scene.shapes[blade_idx].moment_of_inertia());
    let dt_frame = FIXED_DT * FSI_SUBSTEPS as f32;
    let mut sim_time = 0.0_f32;

    struct Frame {
        omega_before: f64,
        omega_after: f64,
        torque: f64,
    }
    let mut frames = Vec::with_capacity(FSI_FRAMES as usize);
    for _ in 0..FSI_FRAMES {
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
        let omega_before = f64::from(scene.shapes[blade_idx].omega());
        step_rigid_bodies(
            &mut scene.shapes,
            fluid.cached_solid_forces(),
            dt_frame,
            None,
        );
        let omega_after = f64::from(scene.shapes[blade_idx].omega());
        frames.push(Frame {
            omega_before,
            omega_after,
            torque,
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
    let dt64 = f64::from(dt_frame);
    let damp = (f64::from(ANGULAR_DAMP_RATE) * dt64).exp();
    let mut sum_torque = 0.0_f64;
    let mut sum_required = 0.0_f64;
    let mut sum_abs_err = 0.0_f64;
    let mut sum_abs_torque = 0.0_f64;
    for f in window {
        let required = inertia * (f.omega_after * damp - f.omega_before) / dt64;
        sum_torque += f.torque;
        sum_required += required;
        sum_abs_err += (f.torque - required).abs();
        sum_abs_torque += f.torque.abs();
    }
    let count = window.len() as f64;
    let mean_torque_gpu = sum_torque / count;
    let mean_required_torque = sum_required / count;
    let torque_rel_err = sum_abs_err / sum_abs_torque.max(1e-9);
    let total_angle_deg = f64::from(scene.shapes[blade_idx].angle_deg()) - init_angle;

    HingeResult {
        n,
        frames: FSI_FRAMES,
        blade_idx,
        dt_frame,
        mean_omega,
        omega_min,
        omega_max,
        mean_torque_gpu,
        mean_required_torque,
        torque_rel_err,
        total_angle_deg,
    }
}
