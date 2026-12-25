use super::emitter::{EmitterGpu, EmitterUniform, MAX_EMITTERS, MatterKind};
use super::tests::{create_headless_device, readback_vec};
use super::*;
use crate::config::{FIXED_DT, PressureSolverKind};
use crate::fluid::fields::{GridDims, SourceUniform, srgb_to_oklab};

#[test]
fn emitter_uniform_matches_wgsl_layout_and_drag_rules() {
    assert_eq!(std::mem::size_of::<EmitterGpu>(), 80);
    assert_eq!(
        std::mem::size_of::<EmitterUniform>(),
        32 + MAX_EMITTERS * 80
    );

    let passive = EmitterGpu::from_drag(
        [0.3, 0.5],
        [0.302, 0.5],
        0.02,
        MatterKind::Smoke,
        0.8,
        [0.8, 0.0, 0.0],
        0.0,
        0.0,
    );
    assert_eq!(passive.jet_power(), 0.0);
    assert!(passive.contains([0.31, 0.5]));
    assert!(!passive.contains([0.4, 0.5]));

    let jet = EmitterGpu::from_drag(
        [0.3, 0.5],
        [0.4, 0.5],
        0.02,
        MatterKind::Smoke,
        0.8,
        [0.8, 0.0, 0.0],
        0.0,
        0.0,
    );
    assert!(jet.jet_power() > 0.5 && (jet.dir_unit()[0] - 1.0).abs() < 1e-5);

    let click_fan = EmitterGpu::from_drag(
        [0.5, 0.5],
        [0.5, 0.5],
        0.03,
        MatterKind::None,
        0.0,
        [0.0; 3],
        0.0,
        1.0,
    );
    assert!((click_fan.jet_power() - 1.0).abs() < 1e-5 && click_fan.dir_unit() == [1.0, 0.0]);
}

#[test]
fn persistent_nozzle_emits_oklab_smoke_without_mouse_input() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 128);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.pressure_solver = PressureSolverKind::Multigrid;

    let cyan = srgb_to_oklab([98.0 / 255.0, 234.0 / 255.0, 211.0 / 255.0]);
    let nozzle = EmitterGpu::smoke([0.5, 0.5], 0.04, 0.75, cyan);
    fluid.write_emitter_uniform(&queue, FIXED_DT, &[nozzle]);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());

    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..20 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let tracer: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let u: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.u.read(), dims.u_faces());
    let v: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.v.read(), dims.v_faces());

    let tn = dims.tracer_n as usize;
    let center = tracer[(tn / 2) * tn + (tn / 2)];
    let max_smoke = tracer.iter().map(|c| c[3]).fold(0.0_f32, f32::max);
    assert!(
        center[3] > 0.4 && max_smoke <= 1.5001,
        "passive nozzle should steadily emit bounded smoke: center={:?}, max={}",
        center,
        max_smoke
    );
    let l_est = center[0] / center[3];
    assert!(
        (l_est - cyan[0]).abs() < 0.05,
        "emitted OKLab lightness mismatch: got {l_est}, expected {}",
        cyan[0]
    );

    let max_vel = u
        .iter()
        .chain(v.iter())
        .map(|x| x.abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_vel < 1e-4,
        "passive omnidirectional nozzle must not disturb still velocity: max_vel={max_vel}"
    );
}

#[test]
fn persistent_fan_drives_divergence_free_jet_in_closed_box() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.pressure_solver = PressureSolverKind::Multigrid;

    let fan = EmitterGpu::fan([0.35, 0.50], [1.0, 0.0], 0.95, 0.045);
    fluid.write_emitter_uniform(&queue, FIXED_DT, &[fan]);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());

    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..30 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let u: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.u.read(), dims.u_faces());
    let v: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.v.read(), dims.v_faces());
    let n = dims.vel_n as usize;
    let dx = dims.dx();

    let u_jet = u[(n / 2) * (n + 1) + (n * 45 / 100)];
    assert!(
        u_jet > 0.25,
        "fan should drive a strong forward jet downstream: u_jet={u_jet}"
    );

    let mut max_div = 0.0_f32;
    for j in 0..n {
        for i in 0..n {
            let d = ((u[j * (n + 1) + i + 1] - u[j * (n + 1) + i])
                + (v[(j + 1) * n + i] - v[j * n + i]))
                / dx;
            assert!(d.is_finite(), "non-finite divergence at ({i}, {j})");
            max_div = max_div.max(d.abs());
        }
    }
    assert!(
        max_div < 0.02,
        "fan jet in closed box must remain divergence-free: max_div={max_div}"
    );
}

#[test]
fn persistent_thermal_emitters_drive_buoyant_plumes() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.pressure_solver = PressureSolverKind::Multigrid;

    let heater = EmitterGpu::thermal([0.30, 0.65], 0.045, 1.10);
    let cooler = EmitterGpu::thermal([0.70, 0.35], 0.045, -1.10);
    fluid.write_emitter_uniform(&queue, FIXED_DT, &[heater, cooler]);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.85, 0.05, SourceUniform::default());

    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..25 {
        fluid.encode_step(&mut enc, 0.0, 0.85, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let temp: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    );
    let v: Vec<f32> = readback_vec(&device, &queue, fluid.buffers.v.read(), dims.v_faces());
    let n = dims.vel_n as usize;

    let hot_i = (0.30 * n as f32) as usize;
    let hot_j = (0.65 * n as f32) as usize;
    let cold_i = (0.70 * n as f32) as usize;
    let cold_j = (0.35 * n as f32) as usize;

    let t_hot = temp[hot_j * n + hot_i][0];
    let t_cold = temp[cold_j * n + cold_i][0];
    let v_hot = v[hot_j * n + hot_i];
    let v_cold = v[cold_j * n + cold_i];

    assert!(t_hot > 0.5, "heater must raise temperature: t_hot={t_hot}");
    assert!(
        t_cold < -0.5,
        "cooler must lower temperature: t_cold={t_cold}"
    );
    assert!(
        v_hot < -0.05,
        "heated gas must rise (negative v in UV y-down): v_hot={v_hot}"
    );
    assert!(
        v_cold > 0.05,
        "cooled gas must sink (positive v in UV y-down): v_cold={v_cold}"
    );
}

#[test]
fn fuel_ignites_exothermically_expands_and_creates_soot() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.boundary = super::boundary::BoundaryConfig::open_top();
    fluid.write_boundary_uniform(&queue, None, None);

    // Inject a fuel cloud in the center with zero initial temperature (must NOT self-ignite).
    let fuel_src = SourceUniform {
        pos_uv: [0.50, 0.55],
        prev_uv: [0.50, 0.55],
        radius_uv: 0.12,
        strength: 1.0,
        mode: 7,
        dt: FIXED_DT * 6.0,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, fuel_src);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    let before: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    );
    let fuel_before: f64 = before.iter().map(|c| f64::from(c[1])).sum();
    let max_burn_before = before.iter().fold(0.0_f32, |acc, c| acc.max(c[2]));
    assert!(
        fuel_before > 20.0 && max_burn_before == 0.0,
        "cold fuel must stay unburned: fuel={fuel_before}, burn={max_burn_before}"
    );

    // Spark the center with mode 8 (Ignite), then let combustion run for 25 steps with buoyancy=0
    // so ANY velocity must come purely from Low-Mach thermal expansion!
    let spark = SourceUniform {
        pos_uv: [0.50, 0.55],
        prev_uv: [0.50, 0.55],
        radius_uv: 0.05,
        strength: 1.0,
        mode: 8,
        dt: FIXED_DT,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, spark);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 0.0, true);
    queue.submit(std::iter::once(enc.finish()));

    let idle = SourceUniform {
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.05, idle);
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..45 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let after: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    );
    let stats: Vec<SimStats> = readback_vec(&device, &queue, &fluid.buffers.stats, 1);
    let fuel_after: f64 = after.iter().map(|c| f64::from(c[1])).sum();
    let max_burn = after.iter().fold(0.0_f32, |acc, c| acc.max(c[2]));

    assert!(
        fuel_after < fuel_before * 0.85 && stats[0].max_temp > 2.0,
        "sparked fuel must burn exothermically: fuel {fuel_before}->{fuel_after}, max_t={}, burn={max_burn}",
        stats[0].max_temp
    );
    assert!(
        stats[0].max_speed > 0.04,
        "thermal expansion must drive outward flow even at zero buoyancy: max_speed={}",
        stats[0].max_speed
    );
    assert!(
        stats[0].max_smoke > 0.02 && stats[0].max_smoke <= 0.65,
        "combustion should generate bounded light charcoal soot: max_smoke={}",
        stats[0].max_smoke
    );
}

#[test]
fn combustion_reaches_real_flame_temp_depletes_o2_and_stays_buoyancy_stable() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    // Sealed closed box: no fresh O2 inflow from boundaries.
    fluid.boundary = super::boundary::BoundaryConfig::closed();
    fluid.write_boundary_uniform(&queue, None, None);

    // Fill a rich fuel core (fuel=1.5 > 1/O2_STOICH) so unburned fuel remains after local O2 runs out.
    let fuel_src = SourceUniform {
        pos_uv: [0.50, 0.55],
        prev_uv: [0.50, 0.55],
        radius_uv: 0.16,
        strength: 1.5,
        mode: 7,
        dt: FIXED_DT * 8.0,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 1.7, 0.05, fuel_src);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 1.7, true);
    queue.submit(std::iter::once(enc.finish()));

    // Spark center above 300 °C ignition threshold.
    let spark = SourceUniform {
        pos_uv: [0.50, 0.55],
        prev_uv: [0.50, 0.55],
        radius_uv: 0.07,
        strength: 1.0,
        mode: 8,
        dt: FIXED_DT,
        ..Default::default()
    };
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 1.7, 0.05, spark);
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.encode_step(&mut enc, 0.0, 1.7, true);
    queue.submit(std::iter::once(enc.finish()));

    // Step 45 frames with full default buoyancy=1.7 to verify ideal-gas buoyancy stays bounded.
    let idle = SourceUniform::default();
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 1.7, 0.05, idle);
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..45 {
        fluid.encode_step(&mut enc, 0.0, 1.7, false);
    }
    queue.submit(std::iter::once(enc.finish()));

    let cells: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.temperature.read(),
        dims.vel_cells(),
    );
    let stats: Vec<SimStats> = readback_vec(&device, &queue, &fluid.buffers.stats, 1);

    let peak_temp_c = crate::scales::low_mach_temp_c(stats[0].max_temp);
    let max_d_o2 = cells.iter().fold(0.0_f32, |acc, c| acc.max(c[3]));
    let any_nan = cells.iter().any(|c| c.iter().any(|v| !v.is_finite()));
    assert!(!any_nan, "combustion & O2 channels must remain finite");
    assert!(
        peak_temp_c > 600.0 && peak_temp_c <= 1420.5,
        "ignited hydrocarbon flame should reach realistic 600..1420 °C, got {peak_temp_c:.1} °C"
    );
    assert!(
        max_d_o2 > 0.70 && max_d_o2 <= 1.0001,
        "rich combustion in sealed box must deplete local O2: max_d_o2={max_d_o2:.3}"
    );
    assert!(
        stats[0].max_speed.is_finite() && stats[0].max_speed < 8.0,
        "ideal-gas density-ratio buoyancy must stay bounded under >600 °C flames: max_speed={}",
        stats[0].max_speed
    );
}

#[test]
fn pulsed_emitter_modulates_on_and_off_in_low_mach() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.pressure_solver = PressureSolverKind::Multigrid;

    let cyan = srgb_to_oklab([98.0 / 255.0, 234.0 / 255.0, 211.0 / 255.0]);
    // 1.0 Hz, 25% duty cycle -> active at t = 0.05, completely silent at t = 0.60.
    let pulsed = EmitterGpu::smoke_jet([0.30, 0.50], [1.0, 0.0], 1.2, 0.04, 1.0, cyan)
        .with_pulse(1.0, 0.25, 0.0);

    // Off-phase check at t = 0.60: must add zero smoke.
    fluid.write_emitter_uniform_at(&queue, FIXED_DT, 0.60, &[pulsed]);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..8 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));
    let tracer_off: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let max_off = tracer_off.iter().fold(0.0_f32, |m, c| m.max(c[3]));
    assert!(
        max_off < 1e-4,
        "pulsed emitter must stay silent during off-duty phase: max_off={max_off:.6}"
    );

    // On-phase check at t = 0.05: must inject brisk smoke & forward jet.
    fluid.write_emitter_uniform_at(&queue, FIXED_DT, 0.05, &[pulsed]);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..12 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));
    let tracer_on: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let max_on = tracer_on.iter().fold(0.0_f32, |m, c| m.max(c[3]));
    assert!(
        max_on > 0.35,
        "pulsed emitter must fire vigorously during on-duty phase: max_on={max_on:.4}"
    );
}

#[test]
fn one_shot_window_arms_from_placement_time_and_expires() {
    let mut em = EmitterGpu::smoke([0.4, 0.5], 0.04, 0.8, [0.5, 0.5, 0.5]).with_one_shot(true);
    assert_eq!(em.one_shot_start(), 0.0);
    em.arm_one_shot(5.0);
    assert_eq!(em.one_shot_start(), 5.0);
    assert!(em.is_one_shot_active(5.05));
    assert!(!em.is_one_shot_expired(5.05));
    assert!(!em.is_one_shot_active(5.20));
    assert!(em.is_one_shot_expired(5.20));
    em.arm_one_shot(0.0);
    assert!(em.is_one_shot_active(0.13 - 1e-4));
    assert!(em.is_one_shot_expired(crate::fluid::emitter::ONE_SHOT_IGNITE_WINDOW));
    assert!(!em.is_one_shot_expired(0.0));
}

#[test]
fn one_shot_emitter_fires_after_placing_it_late_in_low_mach() {
    let (device, queue) = create_headless_device();
    let dims = GridDims::new(64, 64);
    let mut fluid = GpuFluid::new(&device, dims);
    fluid.pressure_solver = PressureSolverKind::Multigrid;

    let cyan = srgb_to_oklab([98.0 / 255.0, 234.0 / 255.0, 211.0 / 255.0]);
    let mut em = EmitterGpu::smoke([0.45, 0.50], 0.05, 1.0, cyan).with_one_shot(true);
    em.arm_one_shot(5.0);

    // Late placement after sim time already exceeded the old hard-coded 0.25 window.
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.write_emitter_uniform_at(&queue, FIXED_DT, 5.30, &[em]);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    for _ in 0..12 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));
    let late: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let late_max = late.iter().fold(0.0_f32, |m, c| m.max(c[3]));
    assert!(
        late_max < 1e-4,
        "expired one-shot must stay silent: late_max={late_max:.6}"
    );

    // Inside the window measured from its own arming time it fires normally.
    let mut enc = device.create_command_encoder(&Default::default());
    fluid.write_emitter_uniform_at(&queue, FIXED_DT, 5.05, &[em]);
    fluid.write_step_uniforms(&queue, FIXED_DT, 0.0, 0.0, 0.0, SourceUniform::default());
    for _ in 0..12 {
        fluid.encode_step(&mut enc, 0.0, 0.0, false);
    }
    queue.submit(std::iter::once(enc.finish()));
    let early: Vec<[f32; 4]> = readback_vec(
        &device,
        &queue,
        fluid.buffers.tracer.read(),
        dims.tracer_cells(),
    );
    let early_max = early.iter().fold(0.0_f32, |m, c| m.max(c[3]));
    assert!(
        early_max > 0.25,
        "newly placed one-shot must fire inside its own window: early_max={early_max:.4}"
    );
}

#[test]
fn emitter_modulation_defaults_and_bounds_are_single_source() {
    use super::emitter::{
        MOD_DUTY_DEFAULT, MOD_DUTY_MAX, MOD_DUTY_MIN, MOD_FREQ_DEFAULT, MOD_FREQ_MIN,
        inject_mod_wgsl, normalize_mod_duty, normalize_mod_freq,
    };

    assert_eq!(normalize_mod_freq(0.0), MOD_FREQ_DEFAULT);
    assert_eq!(normalize_mod_duty(0.0), MOD_DUTY_DEFAULT);
    assert_eq!(normalize_mod_freq(0.01), MOD_FREQ_MIN);
    assert_eq!(normalize_mod_duty(0.01), MOD_DUTY_MIN);
    assert_eq!(normalize_mod_duty(5.0), MOD_DUTY_MAX);

    let emitter = EmitterGpu::smoke([0.4, 0.5], 0.02, 1.0, [0.8, 0.0, 0.0]);
    assert_eq!(emitter.mod_freq(), MOD_FREQ_DEFAULT);
    assert_eq!(emitter.mod_duty(), MOD_DUTY_DEFAULT);

    for src in [
        include_str!("shaders/emitters.wgsl"),
        include_str!("shaders/compressible.wgsl"),
    ] {
        assert!(src.contains("// __EMITTER_MOD_CONSTS__"));
        let injected = inject_mod_wgsl(src);
        assert!(!injected.contains("__EMITTER_MOD_CONSTS__"));
        assert!(injected.contains("fn emitter_mod_freq(raw: f32) -> f32"));
        assert!(injected.contains("fn emitter_mod_duty(raw: f32) -> f32"));
        assert!(injected.contains(&format!(
            "const MOD_FREQ_DEFAULT: f32 = {MOD_FREQ_DEFAULT:?};"
        )));
    }
    let emitters_shader = crate::fluid::tracer_f16::emitters_shader(false);
    assert!(!emitters_shader.contains("__EMITTER_MOD_CONSTS__"));
    assert!(emitters_shader.contains("emitter_mod_freq(e.mod_ctrl.y)"));

    let acoustic = EmitterGpu::acoustic_source([0.5, 0.5], 0.02, 0.05, 3.0, 0.0);
    assert!((acoustic.signed_heat() - 0.05).abs() < 1e-6);
    let weak = EmitterGpu::one_shot_igniter([0.5, 0.5], [1.0, 0.0], 0.02, 0.1);
    assert!((weak.signed_heat() - 0.1).abs() < 1e-6);
    let cold = EmitterGpu::cold_fuel_jet([0.3, 0.5], [1.0, 0.0], 0.5, 0.04, 1.0, 0.02);
    assert!((cold.signed_heat() + 0.02).abs() < 1e-6);
}
