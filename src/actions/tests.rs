use winit::keyboard::{KeyCode, ModifiersState};

use super::*;
use crate::config::{PressureSolverKind, SimConfig, SolverMode, ToneMapKind, ViewLayoutState};
use crate::fluid::GpuFluid;
use crate::fluid::boundary::{BoundaryConfig, BoundaryEdge, BoundaryKind, InflowMode};
use crate::fluid::emitter::{EmitterGpu, EmitterModMode, MatterKind, ThermalMode};
use crate::fluid::fields::GridDims;
use crate::fluid::solid::ShapeGpu;
use crate::presets::PresetId;
use crate::project::ProjectRecipe;
use crate::tool::{SmokeColorConfig, SolidShapeKind, TracerBrushMode};
use crate::ui::state::{SceneAction, SimAction, ToolAction};

#[test]
fn delete_key_ignores_selection_from_another_tool_context() {
    let mut session = crate::session::AppSession::default();
    session.scene.boundary = BoundaryConfig::default();
    session
        .scene
        .paint_boundary_span(BoundaryEdge::Left, 0, 8, BoundaryKind::Inflow, 0.8);
    let port_count = session.scene.boundary.ports.len();
    assert_eq!(port_count, 1);
    session.tool.active = ToolKind::Tracer;

    handle_key_code(
        KeyCode::Delete,
        ModifiersState::empty(),
        &mut session.action_ctx(),
    );
    assert_eq!(session.scene.boundary.ports.len(), 1);

    // Switching tools clears a hidden selection from the previous tool.
    session.tool.active = ToolKind::Boundary;
    session.scene.selection = Some(crate::scene::Selection::Boundary(0));
    handle_key_code(
        KeyCode::Digit1,
        ModifiersState::empty(),
        &mut session.action_ctx(),
    );
    assert_eq!(session.tool.active, ToolKind::Tracer);
    assert_eq!(session.scene.selection, None);
}

#[test]
fn selecting_a_tool_invalidates_active_preset_highlight() {
    let mut session = crate::session::AppSession::default();
    assert_eq!(session.projects.active_preset, Some(PresetId::FreeChamber));
    handle_key_code(
        KeyCode::Digit2,
        ModifiersState::empty(),
        &mut session.action_ctx(),
    );
    assert_eq!(session.tool.active, ToolKind::Stir);
    assert_eq!(session.projects.active_preset, None);
}

#[test]
fn delete_key_removes_selection_visible_under_matching_tool() {
    let mut session = crate::session::AppSession::default();
    session.tool.active = ToolKind::Solid;
    session.scene.push_solid(ShapeGpu::circle(0.4, 0.5, 0.05));
    handle_key_code(
        KeyCode::Delete,
        ModifiersState::empty(),
        &mut session.action_ctx(),
    );
    assert!(session.scene.shapes.is_empty());
}

#[test]
fn sim_actions_update_config_project_and_guard_f16() {
    let mut session = crate::session::AppSession::default();
    let apply = |session: &mut crate::session::AppSession, action: UiAction| {
        apply_ui_action(action, &mut session.action_ctx())
    };

    apply(&mut session, UiAction::Sim(SimAction::SetDomainLength(2.5)));
    assert_eq!(session.projects.active.domain_length_m, 2.5);
    apply(&mut session, UiAction::Sim(SimAction::SetViscosity(0.002)));
    assert_eq!(session.sim.viscosity, 0.002);
    apply(&mut session, UiAction::Sim(SimAction::SetViscosity(999.0)));
    assert_eq!(session.sim.viscosity, crate::scales::MAX_SIM_VISCOSITY);
    apply(&mut session, UiAction::Sim(SimAction::SetBuoyancy(2.2)));
    apply(&mut session, UiAction::Sim(SimAction::SetTempRelax(0.33)));
    apply(&mut session, UiAction::Sim(SimAction::SetVorticity(1.1)));
    assert_eq!(
        (
            session.sim.buoyancy,
            session.sim.temp_relax,
            session.sim.vorticity
        ),
        (2.2, 0.33, 1.1)
    );
    apply(&mut session, UiAction::Sim(SimAction::SetVelGrid(1024)));
    apply(&mut session, UiAction::Sim(SimAction::SetTracerGrid(2048)));
    apply(
        &mut session,
        UiAction::Sim(SimAction::SetPressureSolver(PressureSolverKind::Rbgs)),
    );
    assert_eq!(
        (
            session.sim.vel_grid,
            session.sim.tracer_grid,
            session.sim.pressure_solver
        ),
        (1024, 2048, PressureSolverKind::Rbgs)
    );
    apply(
        &mut session,
        UiAction::Sim(SimAction::SetRefractionPct(42.0)),
    );
    apply(&mut session, UiAction::Sim(SimAction::SetBloom(0.4)));
    apply(
        &mut session,
        UiAction::Sim(SimAction::SetToneMap(ToneMapKind::Filmic)),
    );
    assert_eq!(
        (
            session.sim.refraction_pct,
            session.sim.bloom,
            session.sim.tone_map
        ),
        (42.0, 0.4, ToneMapKind::Filmic)
    );

    apply(
        &mut session,
        UiAction::Sim(SimAction::SetApproxTracerSinglePass(true)),
    );
    apply(
        &mut session,
        UiAction::Sim(SimAction::SetApproxTracerOncePerFrame(true)),
    );
    apply(
        &mut session,
        UiAction::Sim(SimAction::SetApproxHdrHalfRes(true)),
    );
    assert!(session.sim.approx_tracer_single_pass);
    assert!(session.sim.approx_tracer_once_per_frame);
    assert!(session.sim.approx_hdr_half_res);

    apply(
        &mut session,
        UiAction::Sim(SimAction::SetApproxVisualF16(true)),
    );
    assert!(
        !session.sim.approx_visual_f16,
        "f16 toggle must stay disabled without device capability"
    );
    session.ui.f16_available = true;
    apply(
        &mut session,
        UiAction::Sim(SimAction::SetApproxVisualF16(true)),
    );
    assert!(session.sim.approx_visual_f16);

    session
        .projects
        .sync_active_highlight(&session.sim, &session.views, &session.scene);
    assert_eq!(session.projects.active_preset, None);
}

#[test]
fn tool_actions_update_brush_and_emitter_defaults() {
    let mut session = crate::session::AppSession::default();
    let apply = |session: &mut crate::session::AppSession, action: ToolAction| {
        apply_ui_action(UiAction::Tool(action), &mut session.action_ctx())
    };
    let tracer_color = SmokeColorConfig {
        rgb: [10, 20, 30],
        rainbow: true,
    };
    let emitter_color = SmokeColorConfig {
        rgb: [90, 80, 70],
        rainbow: false,
    };
    apply(
        &mut session,
        ToolAction::SetTracerMode(TracerBrushMode::Fuel),
    );
    apply(&mut session, ToolAction::SetTracerColor(tracer_color));
    apply(&mut session, ToolAction::SetTracerRelease(1.4));
    apply(&mut session, ToolAction::SetTracerRadiusPx(31.0));
    apply(&mut session, ToolAction::SetStirStrength(1.2));
    apply(&mut session, ToolAction::SetStirRadiusPx(40.0));
    apply(&mut session, ToolAction::SetTempPower(1.6));
    apply(&mut session, ToolAction::SetTempRadiusPx(33.0));
    apply(
        &mut session,
        ToolAction::SetSolidShape(SolidShapeKind::Wedge),
    );
    apply(&mut session, ToolAction::SetSolidSoftLandingMs(120.0));
    apply(
        &mut session,
        ToolAction::SetBoundaryBrushKind(BoundaryKind::Outflow),
    );
    apply(&mut session, ToolAction::SetBoundaryBrushPct(55.0));
    session.sim.solver_mode = SolverMode::Compressible;
    apply(
        &mut session,
        ToolAction::SetBoundaryBrushMode(InflowMode::MachFreestream),
    );
    apply(&mut session, ToolAction::SetBoundaryBrushSpeed(1.3));
    apply(
        &mut session,
        ToolAction::ApplyEmitterTemplate {
            matter: MatterKind::None,
            thermal: ThermalMode::Heat,
            jet: 0.25,
            mod_mode: crate::fluid::emitter::EmitterModMode::Continuous,
        },
    );
    apply(&mut session, ToolAction::SetEmitterMatter(MatterKind::Fuel));
    apply(&mut session, ToolAction::SetEmitterColor(emitter_color));
    apply(&mut session, ToolAction::SetEmitterMatterRate(1.1));
    apply(
        &mut session,
        ToolAction::SetEmitterThermal(ThermalMode::Cool),
    );
    apply(&mut session, ToolAction::SetEmitterHeatPower(1.7));
    apply(&mut session, ToolAction::SetEmitterJetPower(0.8));
    apply(&mut session, ToolAction::SetEmitterRadiusPx(29.0));

    let t = &session.tool;
    assert_eq!(t.tracer_mode, TracerBrushMode::Fuel);
    assert_eq!(t.tracer_color, tracer_color);
    assert_eq!((t.tracer_release, t.tracer_radius_px), (1.4, 31.0));
    assert_eq!((t.stir_strength, t.stir_radius_px), (1.2, 40.0));
    assert_eq!((t.temp_power, t.temp_radius_px), (1.6, 33.0));
    assert_eq!(t.solid_shape, SolidShapeKind::Wedge);
    assert_eq!(t.solid_soft_landing_ms, 120.0);
    assert_eq!(t.boundary_brush_kind, BoundaryKind::Outflow);
    assert_eq!(t.boundary_brush_pct, 55.0);
    assert_eq!(t.boundary_brush_mode, InflowMode::MachFreestream);
    assert_eq!(t.boundary_brush_speed, 1.3);
    assert_eq!(t.emitter_matter, MatterKind::Fuel);
    assert_eq!(t.emitter_color, emitter_color);
    assert_eq!(t.emitter_matter_rate, 1.1);
    assert_eq!(t.emitter_thermal, ThermalMode::Cool);
    assert_eq!((t.emitter_heat_power, t.emitter_jet_power), (1.7, 0.8));
    assert_eq!(t.emitter_radius_px, 29.0);
}

#[test]
fn scene_actions_edit_shapes_boundaries_and_emitters() {
    let mut session = crate::session::AppSession::default();
    let apply = |session: &mut crate::session::AppSession, action: SceneAction| {
        apply_ui_action(UiAction::Scene(action), &mut session.action_ctx())
    };

    session.scene.push_solid(ShapeGpu::circle(0.4, 0.5, 0.08));
    apply(
        &mut session,
        SceneAction::SetSolidRadius {
            idx: 0,
            radius: 0.15,
        },
    );
    apply(
        &mut session,
        SceneAction::SetSolidHalfExtents {
            idx: 0,
            half_w: 0.2,
            half_h: 0.1,
        },
    );
    apply(
        &mut session,
        SceneAction::SetSolidAngleDeg {
            idx: 0,
            angle_deg: 45.0,
        },
    );
    assert!((session.scene.shapes[0].geom[2] - 0.2).abs() < 1e-6);
    assert!((session.scene.shapes[0].geom[3] - 0.1).abs() < 1e-6);
    assert!((session.scene.shapes[0].angle_deg() - 45.0).abs() < 1e-4);
    apply(&mut session, SceneAction::DeleteSolid(0));
    assert!(session.scene.shapes.is_empty());

    session.sim.solver_mode = SolverMode::Compressible;
    session
        .scene
        .paint_boundary_span(BoundaryEdge::Left, 4, 20, BoundaryKind::Inflow, 0.8);
    assert_eq!(session.scene.selected_boundary_idx(), Some(0));
    apply(
        &mut session,
        SceneAction::SetBoundaryInflowMode {
            idx: 0,
            mode: InflowMode::MachFreestream,
        },
    );
    assert_eq!(
        session.scene.boundary.ports[0].inflow_mode,
        InflowMode::MachFreestream
    );
    assert_eq!(session.tool.boundary_brush_mode, InflowMode::MachFreestream);
    apply(
        &mut session,
        SceneAction::SetBoundarySpeed {
            idx: 0,
            speed: 1.35,
        },
    );
    assert!((session.scene.boundary.ports[0].speed - 1.35).abs() < 1e-4);
    assert!((session.tool.boundary_brush_speed - 1.35).abs() < 1e-4);
    assert_eq!(session.tool.boundary_brush_mode, InflowMode::MachFreestream);
    apply(
        &mut session,
        SceneAction::SetBoundarySpan {
            idx: 0,
            pos_pct: 50.0,
            width_pct: 30.0,
        },
    );
    assert_eq!(session.scene.selected_boundary_idx(), Some(0));
    apply(&mut session, SceneAction::ToggleBoundaryKind(0));
    assert_eq!(session.scene.boundary.ports[0].kind, BoundaryKind::Outflow);
    apply(&mut session, SceneAction::ToggleBoundaryKind(0));
    assert_eq!(session.scene.boundary.ports[0].kind, BoundaryKind::Inflow);
    assert_eq!(
        session.tool.boundary_brush_mode,
        session.scene.boundary.ports[0].inflow_mode
    );
    assert!(
        (session.tool.boundary_brush_speed - session.scene.boundary.ports[0].speed).abs() < 1e-4
    );
    apply(&mut session, SceneAction::DeleteBoundary(0));
    assert!(session.scene.boundary.ports.is_empty());

    apply(&mut session, SceneAction::ApplyWindTunnelBoundary);
    assert_eq!(session.scene.boundary.ports.len(), 2);
    assert_eq!(session.scene.selected_boundary_idx(), Some(0));
    apply(&mut session, SceneAction::ApplyOpenTopBoundary);
    assert_eq!(session.scene.boundary.ports.len(), 1);
    apply(&mut session, SceneAction::ResetBoundaryPorts);
    assert!(session.scene.boundary.ports.is_empty());

    session
        .scene
        .push_emitter(EmitterGpu::smoke([0.5, 0.5], 0.05, 0.8, [0.5, 0.5, 0.5]));
    let color = SmokeColorConfig {
        rgb: [200, 80, 40],
        rainbow: true,
    };
    apply(
        &mut session,
        SceneAction::SetEmitterMatter {
            idx: 0,
            matter: MatterKind::Fuel,
        },
    );
    assert_eq!(session.scene.emitters[0].matter(), MatterKind::Fuel);
    apply(
        &mut session,
        SceneAction::SetEmitterColor {
            idx: 0,
            color,
            oklab: [0.6, 0.1, -0.1],
        },
    );
    assert!(session.scene.emitters[0].is_rainbow());
    let expected_rgb = crate::fluid::fields::oklab_to_srgb([0.6, 0.1, -0.1])
        .map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
    assert_eq!(session.scene.emitters[0].color_rgb_u8(), expected_rgb);
    apply(
        &mut session,
        SceneAction::SetEmitterMatterRate { idx: 0, rate: 1.2 },
    );
    assert!((session.scene.emitters[0].matter_rate() - 1.2).abs() < 1e-4);
    apply(
        &mut session,
        SceneAction::SetEmitterThermalMode {
            idx: 0,
            mode: ThermalMode::Heat,
        },
    );
    assert_eq!(session.scene.emitters[0].thermal_mode(), ThermalMode::Heat);
    assert!(session.scene.emitters[0].signed_heat() > 0.0);
    apply(
        &mut session,
        SceneAction::SetEmitterSignedHeat {
            idx: 0,
            signed_heat: -1.4,
        },
    );
    assert!((session.scene.emitters[0].signed_heat() + 1.4).abs() < 1e-4);
    apply(
        &mut session,
        SceneAction::SetEmitterJetPower { idx: 0, jet: 0.75 },
    );
    assert!((session.scene.emitters[0].jet_power() - 0.75).abs() < 1e-4);
    apply(
        &mut session,
        SceneAction::SetEmitterAngleDeg {
            idx: 0,
            angle_deg: 135.0,
        },
    );
    assert!((session.scene.emitters[0].angle_deg() - 135.0).abs() < 1e-3);
    apply(
        &mut session,
        SceneAction::SetEmitterRadiusUv {
            idx: 0,
            radius_uv: 0.09,
        },
    );
    assert!((session.scene.emitters[0].radius_uv() - 0.09).abs() < 1e-5);
    apply(&mut session, SceneAction::DeleteEmitter(0));
    assert!(session.scene.emitters.is_empty());
}

#[test]
fn keyboard_clears_tools_drawers_and_save_prompt_follow_contract() {
    let mut session = crate::session::AppSession::default();
    let key = |session: &mut crate::session::AppSession, code: KeyCode, mods: ModifiersState| {
        handle_key_code(code, mods, &mut session.action_ctx());
    };
    let apply = |session: &mut crate::session::AppSession, action: UiAction| {
        apply_ui_action(action, &mut session.action_ctx())
    };

    key(&mut session, KeyCode::Space, ModifiersState::empty());
    assert!(session.sim.paused);
    session.pending = Default::default();
    key(&mut session, KeyCode::KeyF, ModifiersState::empty());
    assert_eq!(
        (
            session.pending.tracer,
            session.pending.flow,
            session.pending.temperature,
            session.pending.solids,
            session.pending.boundaries,
            session.pending.emitters
        ),
        (true, true, true, false, false, false)
    );
    assert!(
        session
            .ui
            .toast_msg
            .as_deref()
            .is_some_and(|m| m.contains("Reset all fields"))
    );
    session.pending = Default::default();

    key(&mut session, KeyCode::KeyC, ModifiersState::empty());
    key(&mut session, KeyCode::KeyV, ModifiersState::empty());
    key(&mut session, KeyCode::KeyH, ModifiersState::empty());
    key(&mut session, KeyCode::KeyX, ModifiersState::empty());
    key(&mut session, KeyCode::KeyB, ModifiersState::empty());
    key(&mut session, KeyCode::KeyE, ModifiersState::empty());
    assert_eq!(
        (
            session.pending.tracer,
            session.pending.flow,
            session.pending.temperature,
            session.pending.solids,
            session.pending.boundaries,
            session.pending.emitters
        ),
        (true, true, true, true, true, true)
    );
    assert!(
        session
            .ui
            .toast_msg
            .as_deref()
            .is_some_and(|m| m.contains("Clear temperature"))
    );
    session.ui.toast_msg = None;
    session.sim.solver_mode = SolverMode::Compressible;
    key(&mut session, KeyCode::KeyH, ModifiersState::empty());
    assert!(
        session
            .ui
            .toast_msg
            .as_deref()
            .is_some_and(|m| m.contains("Reset flow & ambient"))
    );

    let tool_map = [
        (KeyCode::Digit1, ToolKind::Tracer),
        (KeyCode::Digit2, ToolKind::Stir),
        (KeyCode::Digit3, ToolKind::Temperature),
        (KeyCode::Digit4, ToolKind::Solid),
        (KeyCode::Digit5, ToolKind::Boundary),
        (KeyCode::Digit6, ToolKind::Emitter),
    ];
    for (code, expected) in tool_map {
        key(&mut session, code, ModifiersState::empty());
        assert_eq!(session.tool.active, expected);
    }

    let left = session.ui.left_open;
    key(&mut session, KeyCode::BracketLeft, ModifiersState::empty());
    assert_eq!(session.ui.left_open, !left);
    key(&mut session, KeyCode::KeyM, ModifiersState::empty());
    assert_eq!(session.ui.left_open, left);
    let right = session.ui.right_open;
    key(&mut session, KeyCode::Tab, ModifiersState::empty());
    assert_eq!(session.ui.right_open, !right);
    key(&mut session, KeyCode::KeyT, ModifiersState::empty());
    assert_eq!(session.ui.right_tab, RightTab::Physics);
    assert!(!session.ui.clean_view && !session.canvas_input.clean_view);
    key(&mut session, KeyCode::KeyO, ModifiersState::empty());
    assert!(session.ui.clean_view && session.canvas_input.clean_view);
    key(&mut session, KeyCode::KeyO, ModifiersState::empty());
    assert!(!session.ui.clean_view && !session.canvas_input.clean_view);

    session.views = crate::config::ViewLayoutState::default();
    session.views.swap_with_main(0);
    assert_ne!(session.views.main, crate::config::ViewKind::Tracer);
    key(&mut session, KeyCode::Digit0, ModifiersState::empty());
    assert_eq!(session.views.main, crate::config::ViewKind::Tracer);

    key(&mut session, KeyCode::KeyP, ModifiersState::empty());
    assert!(session.ui.presets_open);
    apply(&mut session, UiAction::ToggleRegimeMenu);
    assert!(session.ui.regime_menu_open && !session.ui.presets_open);
    apply(&mut session, UiAction::ToggleClearMenu);
    assert!(session.ui.clear_menu_open && !session.ui.regime_menu_open);
    key(&mut session, KeyCode::Escape, ModifiersState::empty());
    assert!(!session.ui.any_popover_open());
    session.scene.selection = Some(crate::scene::Selection::Emitter(0));
    session.canvas_input.lmb_down = true;
    key(&mut session, KeyCode::Escape, ModifiersState::empty());
    assert_eq!(session.scene.selection, None);
    assert!(!session.canvas_input.lmb_down);

    let ctrl = ModifiersState::CONTROL;
    key(&mut session, KeyCode::KeyS, ctrl);
    assert!(session.ui.presets_open && session.ui.save_prompt_open);
    apply(&mut session, UiAction::CloseSavePrompt);
    assert!(!session.ui.save_prompt_open);
}

#[test]
fn load_preset_keeps_highlight_through_action_sync_and_recipe_apply() {
    let mut session = crate::session::AppSession::default();
    apply_ui_action(
        UiAction::LoadPreset(PresetId::KarmanVortex),
        &mut session.action_ctx(),
    );
    assert_eq!(session.projects.active_preset, Some(PresetId::KarmanVortex));
    assert!(session.pending_recipe.is_some());

    // Frame order: sync after actions must skip while a recipe is pending.
    session.sync_project_after_actions();
    assert_eq!(session.projects.active_preset, Some(PresetId::KarmanVortex));

    let (device, _queue) = crate::test_support::create_headless_device();
    let mut fluid = GpuFluid::new(&device, GridDims::new(64, 64));
    let mut enc = device.create_command_encoder(&Default::default());
    let recipe = session.pending_recipe.take().expect("queued preset recipe");
    recipe.apply(
        &mut session.sim,
        &mut session.views,
        &mut fluid,
        &mut session.scene,
        &mut enc,
    );
    session
        .projects
        .capture_live_baseline(&session.sim, &session.views, &session.scene);
    session.sync_project_after_actions();
    assert_eq!(session.projects.active_preset, Some(PresetId::KarmanVortex));

    // Ordinary edits after the load still clear the highlight on the next frame sync.
    apply_ui_action(
        UiAction::Sim(SimAction::SetBloom(0.33)),
        &mut session.action_ctx(),
    );
    session.sync_project_after_actions();
    assert_eq!(session.projects.active_preset, None);
}

#[test]
fn pending_recipe_keeps_highlight_across_failed_surface_frame() {
    let mut session = crate::session::AppSession::default();
    apply_ui_action(
        UiAction::LoadPreset(PresetId::KarmanVortex),
        &mut session.action_ctx(),
    );
    assert!(session.pending_recipe.is_some());
    // End of the action frame (would be followed by a surface Timeout/Occluded return).
    session.sync_project_after_actions();
    assert_eq!(session.projects.active_preset, Some(PresetId::KarmanVortex));
    assert!(session.pending_recipe.is_some());

    // Start of the next frame: the pending recipe is still queued, so frame-start sync must skip too.
    session.sync_project_after_actions();
    assert_eq!(session.projects.active_preset, Some(PresetId::KarmanVortex));
    assert!(session.pending_recipe.is_some());
}

#[test]
fn solver_mode_switch_normalizes_boundary_mode_and_fuel_brushes() {
    let mut session = crate::session::AppSession::default();
    let apply = |session: &mut crate::session::AppSession, action: UiAction| {
        apply_ui_action(action, &mut session.action_ctx())
    };
    session
        .scene
        .paint_boundary_span(BoundaryEdge::Left, 0, 16, BoundaryKind::Inflow, 0.8);
    session
        .scene
        .boundary
        .set_port_inflow_mode(0, InflowMode::MachFreestream);
    session.tool.boundary_brush_mode = InflowMode::MachFreestream;
    session.tool.tracer_mode = crate::tool::TracerBrushMode::Fuel;
    session.tool.emitter_matter = MatterKind::Fuel;

    apply(
        &mut session,
        UiAction::SetSolverMode(SolverMode::Compressible),
    );
    assert_eq!(session.sim.solver_mode, SolverMode::Compressible);
    assert_eq!(session.tool.tracer_mode, crate::tool::TracerBrushMode::Fuel);
    assert_eq!(session.tool.emitter_matter, MatterKind::Fuel);

    session.tool.boundary_brush_mode = InflowMode::MachFreestream;
    apply(
        &mut session,
        UiAction::SetSolverMode(SolverMode::Incompressible),
    );
    assert_eq!(
        session.scene.boundary.ports[0].inflow_mode,
        InflowMode::TotalPressurePlenum
    );
    assert_eq!(
        session.tool.boundary_brush_mode,
        InflowMode::TotalPressurePlenum
    );
}

#[test]
fn copy_paste_and_duplicate_work_for_solids_and_emitters_with_undo() {
    let mut session = crate::session::AppSession::default();
    session.tool.active = ToolKind::Select;
    let mut solid = ShapeGpu::airfoil(0.30, 0.50, 0.12, 0.025, 0.2);
    solid.set_velocity([1.5, -0.8]);
    solid.set_omega(4.0);
    session.scene.push_solid(solid);
    session.history.reset_to(&session.scene);

    let ctrl = ModifiersState::CONTROL;
    // Ctrl+C copies the selected airfoil (stripping transient velocities).
    handle_key_code(KeyCode::KeyC, ctrl, &mut session.action_ctx());
    assert!(session.clipboard.is_some());

    // Ctrl+V with pointer over viewport pastes directly at cursor UV and commits Undo.
    session.canvas_input.pointer_uv = Some([0.65, 0.40]);
    handle_key_code(KeyCode::KeyV, ctrl, &mut session.action_ctx());
    assert_eq!(session.scene.shapes.len(), 2);
    let pasted = session.scene.shapes[1];
    assert!((pasted.center()[0] - 0.65).abs() < 1e-4);
    assert!((pasted.center()[1] - 0.40).abs() < 1e-4);
    assert_eq!(pasted.velocity(), [0.0, 0.0]);
    assert_eq!(pasted.omega(), 0.0);
    assert_eq!(session.scene.selection, Some(Selection::Solid(1)));

    // Ctrl+Z undoes the paste cleanly.
    handle_key_code(KeyCode::KeyZ, ctrl, &mut session.action_ctx());
    assert_eq!(session.scene.shapes.len(), 1);

    // Ctrl+D duplicates an Emitter cleanly next to the original.
    session.sim.solver_mode = SolverMode::Compressible;
    let em = EmitterGpu::acoustic_source([0.25, 0.50], 0.02, 1.5, 6.5, 0.25);
    session.scene.push_emitter(em);
    handle_key_code(KeyCode::KeyD, ctrl, &mut session.action_ctx());
    assert_eq!(session.scene.emitters.len(), 2);
    assert_eq!(session.scene.selection, Some(Selection::Emitter(1)));
    assert!(session.scene.emitters[1].is_acoustic());
    assert!((session.scene.emitters[1].pos()[0] - 0.295).abs() < 1e-4);
}

#[test]
fn select_tool_cross_picks_solids_emitters_and_boundaries_without_creating_objects() {
    let mut session = crate::session::AppSession::default();
    session.scene.push_solid(ShapeGpu::circle(0.55, 0.50, 0.08));
    session.scene.push_emitter(EmitterGpu::acoustic_source(
        [0.25, 0.50],
        0.025,
        1.5,
        6.0,
        0.0,
    ));
    session.scene.selection = None;

    // Bare 'S' activates Select tool without triggering Save.
    handle_key_code(
        KeyCode::KeyS,
        ModifiersState::empty(),
        &mut session.action_ctx(),
    );
    assert_eq!(session.tool.active, ToolKind::Select);

    // Click Solid directly in Select tool.
    session.canvas_input.pointer_uv = Some([0.55, 0.50]);
    session.canvas_input.handle_mouse_button(
        &mut session.tool,
        &mut session.scene,
        &mut session.prev_sim_uv,
        600.0,
        0.0,
        winit::event::MouseButton::Left,
        true,
    );
    session.canvas_input.handle_mouse_button(
        &mut session.tool,
        &mut session.scene,
        &mut session.prev_sim_uv,
        600.0,
        0.0,
        winit::event::MouseButton::Left,
        false,
    );
    assert_eq!(session.scene.selection, Some(Selection::Solid(0)));

    // Click Emitter directly without switching tools.
    session.canvas_input.pointer_uv = Some([0.25, 0.50]);
    session.canvas_input.handle_mouse_button(
        &mut session.tool,
        &mut session.scene,
        &mut session.prev_sim_uv,
        600.0,
        0.0,
        winit::event::MouseButton::Left,
        true,
    );
    session.canvas_input.handle_mouse_button(
        &mut session.tool,
        &mut session.scene,
        &mut session.prev_sim_uv,
        600.0,
        0.0,
        winit::event::MouseButton::Left,
        false,
    );
    assert_eq!(session.scene.selection, Some(Selection::Emitter(0)));

    // Dragging blank space in Select clears selection and creates zero stray objects.
    session.canvas_input.pointer_uv = Some([0.85, 0.85]);
    session.canvas_input.handle_mouse_button(
        &mut session.tool,
        &mut session.scene,
        &mut session.prev_sim_uv,
        600.0,
        0.0,
        winit::event::MouseButton::Left,
        true,
    );
    session.canvas_input.pointer_uv = Some([0.92, 0.92]);
    session.canvas_input.handle_mouse_button(
        &mut session.tool,
        &mut session.scene,
        &mut session.prev_sim_uv,
        600.0,
        0.0,
        winit::event::MouseButton::Left,
        false,
    );
    assert_eq!(session.scene.selection, None);
    assert_eq!(session.scene.shapes.len(), 1);
    assert_eq!(session.scene.emitters.len(), 1);
}

fn session_with_recipe(recipe: ProjectRecipe) -> crate::session::AppSession {
    let mut session = crate::session::AppSession::default();
    session.sim.solver_mode = recipe.solver_mode;
    session.projects.active = recipe.clone();
    session.projects.active_preset = None;
    session.scene.boundary = recipe.boundary.clone();
    session.scene.shapes = recipe.shapes.clone();
    session.scene.emitters = recipe.emitters.clone();
    session.history.reset_to(&session.scene);
    session
}

fn assert_low_mach_inflow_safe(boundary: &BoundaryConfig) {
    for port in boundary
        .ports
        .iter()
        .filter(|p| p.kind == BoundaryKind::Inflow)
    {
        assert_eq!(port.inflow_mode, InflowMode::TotalPressurePlenum);
        assert!((0.10..=2.50).contains(&port.speed));
    }
    let uniform = boundary.to_uniform(None, None);
    for edge in BoundaryEdge::ALL {
        let bin = uniform.bins[0][edge as usize];
        assert!(
            !(10.0..=12.5).contains(&bin),
            "Low-Mach boundary must not encode MACH_BIN_OFFSET: bin={bin}"
        );
    }
}

#[test]
fn solver_mode_switch_then_reset_normalizes_boundary_for_low_mach() {
    let recipe = PresetId::SupersonicWedge.to_recipe();
    assert_eq!(
        recipe.boundary.ports[0].inflow_mode,
        InflowMode::MachFreestream
    );
    let mut session = session_with_recipe(recipe);
    let apply = |session: &mut crate::session::AppSession, action: UiAction| {
        apply_ui_action(action, &mut session.action_ctx())
    };

    apply(
        &mut session,
        UiAction::SetSolverMode(SolverMode::Incompressible),
    );
    assert_low_mach_inflow_safe(&session.scene.boundary);
    assert_eq!(
        session.projects.active.solver_mode,
        SolverMode::Incompressible
    );
    assert_eq!(session.projects.active.boundary, session.scene.boundary);
    assert_eq!(session.sim.solver_mode, SolverMode::Incompressible);

    apply(&mut session, UiAction::ResetCurrentScene);
    let reset_recipe = session.pending_recipe.take().expect("reset recipe queued");
    assert_eq!(reset_recipe.solver_mode, SolverMode::Incompressible);
    assert_low_mach_inflow_safe(&reset_recipe.boundary);
}

#[test]
fn project_recipe_apply_normalizes_stale_boundary_and_emitters_for_low_mach() {
    let (device, _queue) = crate::test_support::create_headless_device();
    let mut recipe = PresetId::SupersonicWedge.to_recipe();
    recipe
        .emitters
        .push(EmitterGpu::acoustic_source([0.5, 0.5], 0.02, 1.5, 6.0, 0.0));
    recipe.solver_mode = SolverMode::Incompressible;
    assert_eq!(
        recipe.boundary.ports[0].inflow_mode,
        InflowMode::MachFreestream
    );
    assert!(recipe.emitters.iter().any(|e| e.is_acoustic()));

    let mut fluid = GpuFluid::new(&device, GridDims::new(64, 64));
    let mut sim = SimConfig::default();
    let mut views = ViewLayoutState::default();
    let mut scene = crate::scene::SceneObjects::default();
    let mut enc = device.create_command_encoder(&Default::default());
    recipe.apply(&mut sim, &mut views, &mut fluid, &mut scene, &mut enc);

    assert_eq!(sim.solver_mode, SolverMode::Incompressible);
    assert_low_mach_inflow_safe(&scene.boundary);
    assert_eq!(fluid.boundary, scene.boundary);
    assert!(scene.emitters.iter().all(|e| !e.is_acoustic()));
    assert!(
        scene
            .emitters
            .iter()
            .all(|e| e.mod_mode() == EmitterModMode::Continuous)
    );
}

#[test]
fn solver_mode_switch_then_undo_keeps_boundary_normalized_for_current_mode() {
    let mut session = session_with_recipe(PresetId::SupersonicWedge.to_recipe());
    let apply = |session: &mut crate::session::AppSession, action: UiAction| {
        apply_ui_action(action, &mut session.action_ctx())
    };
    apply(
        &mut session,
        UiAction::SetSolverMode(SolverMode::Incompressible),
    );
    assert!(
        session.history.commit_if_changed(&session.scene),
        "mode switch must be committed before Undo restores the Mach snapshot"
    );
    apply(&mut session, UiAction::Undo);
    assert_eq!(session.sim.solver_mode, SolverMode::Incompressible);
    assert_low_mach_inflow_safe(&session.scene.boundary);
    assert!(
        session.history.can_redo(),
        "normalized Undo must keep redo stack"
    );
    assert!(
        !session.history.commit_if_changed(&session.scene),
        "normalized Undo must not re-commit next frame"
    );
    apply(&mut session, UiAction::Redo);
    assert_low_mach_inflow_safe(&session.scene.boundary);
    assert!(!session.history.commit_if_changed(&session.scene));
}

#[test]
fn solver_mode_roundtrip_restores_mach_and_keeps_plenum_origin() {
    let mut mach_session = session_with_recipe(PresetId::SupersonicWedge.to_recipe());
    let apply = |session: &mut crate::session::AppSession, action: UiAction| {
        apply_ui_action(action, &mut session.action_ctx())
    };
    apply(
        &mut mach_session,
        UiAction::SetSolverMode(SolverMode::Incompressible),
    );
    assert_low_mach_inflow_safe(&mach_session.scene.boundary);
    apply(
        &mut mach_session,
        UiAction::SetSolverMode(SolverMode::Compressible),
    );
    let port = mach_session.scene.boundary.ports[0];
    assert_eq!(port.inflow_mode, InflowMode::MachFreestream);
    assert!((port.speed - 2.0).abs() < 1e-5);
    assert_eq!(
        mach_session.scene.boundary.to_uniform(None, None).bins[0][0],
        crate::fluid::boundary::MACH_BIN_OFFSET + 2.0
    );
    assert_eq!(
        mach_session.projects.active.boundary,
        mach_session.scene.boundary
    );

    let plenum_recipe = PresetId::RocketEngine.to_recipe();
    let plenum_speeds: Vec<f32> = plenum_recipe
        .boundary
        .ports
        .iter()
        .filter(|p| p.kind == BoundaryKind::Inflow)
        .map(|p| p.speed)
        .collect();
    let mut plenum_session = session_with_recipe(plenum_recipe);
    apply(
        &mut plenum_session,
        UiAction::SetSolverMode(SolverMode::Incompressible),
    );
    apply(
        &mut plenum_session,
        UiAction::SetSolverMode(SolverMode::Compressible),
    );
    let after: Vec<(InflowMode, f32)> = plenum_session
        .scene
        .boundary
        .ports
        .iter()
        .filter(|p| p.kind == BoundaryKind::Inflow)
        .map(|p| (p.inflow_mode, p.speed))
        .collect();
    assert!(
        after
            .iter()
            .all(|(mode, _)| *mode == InflowMode::TotalPressurePlenum)
    );
    for ((_, after_speed), before_speed) in after.iter().zip(plenum_speeds) {
        assert!((after_speed - before_speed).abs() < 1e-5);
    }
}

#[test]
fn low_mach_normalizes_acoustic_emitters_and_tool_mode() {
    let recipe = PresetId::AcousticDoubleSlit.to_recipe();
    assert!(recipe.emitters.iter().any(|e| e.is_acoustic()));
    let mut session = session_with_recipe(recipe);
    session.tool.emitter_mod_mode = EmitterModMode::Acoustic;
    session.tool.emitter_thermal = ThermalMode::Heat;

    apply_ui_action(
        UiAction::SetSolverMode(SolverMode::Incompressible),
        &mut session.action_ctx(),
    );
    assert!(session.scene.emitters.iter().all(|e| !e.is_acoustic()));
    assert!(
        session
            .scene
            .emitters
            .iter()
            .all(|e| e.mod_mode() == EmitterModMode::Continuous)
    );
    assert_eq!(session.tool.emitter_mod_mode, EmitterModMode::Continuous);
    assert!(
        session
            .projects
            .active
            .emitters
            .iter()
            .all(|e| !e.is_acoustic())
    );

    apply_ui_action(
        UiAction::Scene(SceneAction::SetEmitterModMode {
            idx: 0,
            mode: EmitterModMode::Acoustic,
        }),
        &mut session.action_ctx(),
    );
    assert_eq!(
        session.scene.emitters[0].mod_mode(),
        EmitterModMode::Continuous
    );
    apply_ui_action(
        UiAction::Tool(ToolAction::SetEmitterModMode(EmitterModMode::Acoustic)),
        &mut session.action_ctx(),
    );
    assert_eq!(session.tool.emitter_mod_mode, EmitterModMode::Continuous);
}

#[test]
fn low_mach_rejects_mach_boundary_brush_and_actions() {
    let mut session = crate::session::AppSession::default();
    assert_eq!(session.sim.solver_mode, SolverMode::Incompressible);
    session.tool.boundary_brush_mode = InflowMode::MachFreestream;
    apply_ui_action(
        UiAction::Tool(ToolAction::SetBoundaryBrushMode(InflowMode::MachFreestream)),
        &mut session.action_ctx(),
    );
    assert_eq!(
        session.tool.boundary_brush_mode,
        InflowMode::TotalPressurePlenum
    );
    session
        .scene
        .paint_boundary_span(BoundaryEdge::Left, 0, 16, BoundaryKind::Inflow, 0.8);
    apply_ui_action(
        UiAction::Scene(SceneAction::SetBoundaryInflowMode {
            idx: 0,
            mode: InflowMode::MachFreestream,
        }),
        &mut session.action_ctx(),
    );
    assert_low_mach_inflow_safe(&session.scene.boundary);
    assert_eq!(
        session.tool.boundary_brush_mode,
        InflowMode::TotalPressurePlenum
    );
}

#[test]
fn low_mach_paste_and_duplicate_normalize_acoustic_emitter() {
    let mut session = crate::session::AppSession::default();
    session.sim.solver_mode = SolverMode::Incompressible;
    session.tool.active = ToolKind::Select;
    session.clipboard = Some(crate::scene::ClipboardItem::Emitter(
        EmitterGpu::acoustic_source([0.4, 0.5], 0.03, 1.5, 6.0, 0.0),
    ));
    apply_ui_action(UiAction::PasteClipboard, &mut session.action_ctx());
    assert_eq!(session.scene.emitters.len(), 1);
    assert!(session.scene.emitters.iter().all(|e| !e.is_acoustic()));
    assert_eq!(
        session.scene.emitters[0].mod_mode(),
        EmitterModMode::Continuous
    );
    apply_ui_action(UiAction::DuplicateSelection, &mut session.action_ctx());
    assert_eq!(session.scene.emitters.len(), 2);
    assert!(session.scene.emitters.iter().all(|e| !e.is_acoustic()));
    assert!(
        session
            .scene
            .emitters
            .iter()
            .all(|e| e.mod_mode() == EmitterModMode::Continuous)
    );
}

#[test]
fn save_prompt_focus_is_requested_once_and_cleaned_on_close() {
    let mut session = crate::session::AppSession::default();
    assert!(!session.ui.save_prompt_focus_pending);
    apply_ui_action(UiAction::OpenSavePrompt, &mut session.action_ctx());
    assert!(session.ui.save_prompt_open);
    assert!(session.ui.save_prompt_focus_pending);
    apply_ui_action(UiAction::CloseSavePrompt, &mut session.action_ctx());
    assert!(!session.ui.save_prompt_open);
    assert!(!session.ui.save_prompt_focus_pending);

    apply_ui_action(UiAction::OpenSavePrompt, &mut session.action_ctx());
    apply_ui_action(UiAction::TogglePresetsMenu, &mut session.action_ctx());
    assert!(!session.ui.save_prompt_open);
    assert!(!session.ui.save_prompt_focus_pending);
}

#[test]
fn repeated_paste_at_static_pointer_cascades_and_boundary_copy_reports() {
    let mut session = crate::session::AppSession::default();
    session.tool.active = ToolKind::Select;
    session.scene.push_solid(ShapeGpu::circle(0.20, 0.20, 0.04));
    session.scene.selection = Some(crate::scene::Selection::Solid(0));
    apply_ui_action(UiAction::CopySelection, &mut session.action_ctx());
    assert!(session.clipboard.is_some());

    session.canvas_input.pointer_uv = Some([0.30, 0.30]);
    for _ in 0..3 {
        apply_ui_action(UiAction::PasteClipboard, &mut session.action_ctx());
    }
    assert_eq!(session.scene.shapes.len(), 4);
    let centers: Vec<[f32; 2]> = session.scene.shapes[1..]
        .iter()
        .map(|s| s.center())
        .collect();
    assert!((centers[0][0] - 0.30).abs() < 1e-5 && (centers[0][1] - 0.30).abs() < 1e-5);
    assert!((centers[1][0] - 0.34).abs() < 1e-5 && (centers[1][1] - 0.34).abs() < 1e-5);
    assert!((centers[2][0] - 0.38).abs() < 1e-5 && (centers[2][1] - 0.38).abs() < 1e-5);

    session.scene.selection = Some(crate::scene::Selection::Boundary(0));
    session
        .scene
        .paint_boundary_span(BoundaryEdge::Left, 0, 8, BoundaryKind::Inflow, 0.8);
    session.scene.selection = Some(crate::scene::Selection::Boundary(0));
    session.clipboard = None;
    apply_ui_action(UiAction::CopySelection, &mut session.action_ctx());
    assert!(session.clipboard.is_none());
    assert!(
        session
            .ui
            .toast_msg
            .as_deref()
            .is_some_and(|m| m.contains("Boundary vents cannot be copied"))
    );
}

#[test]
fn cross_tool_wheel_does_not_touch_foreign_selection() {
    let mut session = crate::session::AppSession::default();
    session.scene.push_solid(ShapeGpu::circle(0.4, 0.5, 0.05));
    session.scene.selection = Some(crate::scene::Selection::Solid(0));
    session.tool.active = ToolKind::Boundary;
    let r0 = session.scene.shapes[0].geom[2];
    let pct0 = session.tool.boundary_brush_pct;
    session
        .canvas_input
        .handle_mouse_wheel(&mut session.tool, &mut session.scene, 1.0, 400.0);
    assert_eq!(session.scene.shapes[0].geom[2], r0);
    assert_ne!(session.tool.boundary_brush_pct, pct0);

    session.tool.active = ToolKind::Solid;
    session.scene.selection = Some(crate::scene::Selection::Emitter(0));
    session
        .scene
        .push_emitter(EmitterGpu::fan([0.6, 0.5], [1.0, 0.0], 0.9, 0.03));
    session.scene.selection = Some(crate::scene::Selection::Emitter(0));
    let em_r0 = session.scene.emitters[0].radius_uv();
    session.tool.active = ToolKind::Boundary;
    session
        .canvas_input
        .handle_mouse_wheel(&mut session.tool, &mut session.scene, 2.0, 400.0);
    assert_eq!(session.scene.emitters[0].radius_uv(), em_r0);
}

#[test]
fn opening_projects_reports_corrupt_files_and_keeps_saved_entries() {
    let tmp = std::env::temp_dir().join(format!(
        "gaslab_actions_corrupt_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(tmp.join("broken.gaslab"), "{ nope").unwrap();
    let mut session = crate::session::AppSession {
        projects: ProjectStore::with_dir(tmp.clone()),
        ..Default::default()
    };
    assert_eq!(session.projects.load_errors.len(), 1);
    apply_ui_action(UiAction::TogglePresetsMenu, &mut session.action_ctx());
    assert!(session.ui.presets_open);
    assert!(
        session
            .ui
            .toast_msg
            .as_deref()
            .is_some_and(|m| m.contains("could not be loaded"))
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn pasting_clipboard_type_with_incompatible_tool_switches_to_select() {
    let mut session = crate::session::AppSession::default();
    session.tool.active = ToolKind::Solid;
    session.clipboard = Some(crate::scene::ClipboardItem::Emitter(EmitterGpu::fan(
        [0.4, 0.5],
        [1.0, 0.0],
        0.9,
        0.03,
    )));
    session.canvas_input.pointer_uv = Some([0.50, 0.50]);
    apply_ui_action(UiAction::PasteClipboard, &mut session.action_ctx());
    assert_eq!(session.tool.active, ToolKind::Select);
    assert_eq!(session.scene.selection, Some(Selection::Emitter(0)));
    assert_eq!(
        session.scene.selection_for_tool(session.tool.active),
        session.scene.selection
    );

    session.tool.active = ToolKind::Emitter;
    session.clipboard = Some(crate::scene::ClipboardItem::Solid(ShapeGpu::circle(
        0.3, 0.3, 0.04,
    )));
    let solid_count = session.scene.shapes.len();
    apply_ui_action(UiAction::PasteClipboard, &mut session.action_ctx());
    assert_eq!(session.scene.shapes.len(), solid_count + 1);
    assert_eq!(session.tool.active, ToolKind::Select);
    assert!(matches!(session.scene.selection, Some(Selection::Solid(_))));
    assert_eq!(
        session.scene.selection_for_tool(session.tool.active),
        session.scene.selection
    );
}

#[test]
fn one_shot_mode_change_and_paste_arm_from_current_sim_time() {
    let mut session = crate::session::AppSession {
        sim_time: 5.0,
        ..Default::default()
    };
    let mut em = EmitterGpu::smoke([0.4, 0.5], 0.04, 0.8, [0.5, 0.5, 0.5]);
    em.arm_one_shot(0.0);
    session.scene.push_emitter(em);
    apply_ui_action(
        UiAction::Scene(SceneAction::SetEmitterModMode {
            idx: 0,
            mode: EmitterModMode::OneShot,
        }),
        &mut session.action_ctx(),
    );
    let em = session.scene.emitters[0];
    assert!(em.is_one_shot());
    assert_eq!(em.one_shot_start(), 5.0);
    assert!(em.is_one_shot_active(5.05));
    assert!(em.is_one_shot_expired(5.20));

    session.sim_time = 9.0;
    session.clipboard = Some(crate::scene::ClipboardItem::Emitter(em));
    apply_ui_action(UiAction::PasteClipboard, &mut session.action_ctx());
    let pasted = *session.scene.emitters.last().unwrap();
    assert_eq!(pasted.one_shot_start(), 9.0);
    assert!(pasted.is_one_shot_active(9.05));
}
