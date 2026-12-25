use winit::event::MouseButton;

use super::*;
use crate::fluid::boundary::InflowMode;
use crate::fluid::emitter::EmitterGpu;
use crate::fluid::fields::GridDims;
use crate::fluid::solid::{ShapeGpu, SolidMotion};
use crate::scene::SceneObjects;
use crate::tool::ToolState;

#[test]
fn cancel_interaction_releases_buttons_drag_and_pending_clicks() {
    let mut input = CanvasInputState {
        lmb_down: true,
        rmb_down: true,
        drag: DragMode::CreateSolid { origin: [0.2, 0.2] },
        pointer_pt: Some([10.0, 20.0]),
        pointer_uv: Some([0.5, 0.5]),
        ..Default::default()
    };
    input.record_paint_click(ToolKind::Tracer);
    assert!(!input.pending_clicks.is_empty());

    input.cancel_interaction();
    assert!(!input.lmb_down && !input.rmb_down);
    assert_eq!(input.drag, DragMode::None);
    assert!(input.pending_clicks.is_empty());
}

#[test]
fn short_click_between_frames_is_emitted_on_next_step() {
    let mut input = CanvasInputState {
        pointer_pt: Some([120.0, 160.0]),
        pointer_uv: Some([0.3, 0.4]),
        ..Default::default()
    };
    let mut tool = ToolState::default();
    let mut scene = SceneObjects::default();
    let mut prev = None;

    input.record_paint_click(tool.active);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        400.0,
        1.0,
        MouseButton::Left,
        true,
    );
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        400.0,
        1.0,
        MouseButton::Left,
        false,
    );
    assert!(!input.lmb_down);

    // The pointer may already have moved away before the next simulation step.
    input.pointer_uv = Some([0.8, 0.8]);
    let mut step_prev = None;
    let (src, has_source) = input.build_source_uniform(
        &tool,
        &mut step_prev,
        GridDims::new(64, 64),
        400.0,
        1,
        1.0,
        SolverMode::Incompressible,
    );
    assert!(has_source);
    assert_eq!(src.mode, 1);
    assert_eq!(src.pos_uv, [0.3, 0.4]);
    assert_eq!(src.prev_uv, [0.3, 0.4]);
    assert!(src.dt > FIXED_DT);
    assert_eq!(step_prev, Some([0.3, 0.4]));
    assert!(input.pending_clicks.is_empty());

    let (_, has_second) = input.build_source_uniform(
        &tool,
        &mut step_prev,
        GridDims::new(64, 64),
        400.0,
        1,
        0.01,
        SolverMode::Incompressible,
    );
    assert!(!has_second);
}

#[test]
fn wheel_emitter_radius_reaches_uv_endpoints() {
    let mut tool = ToolState {
        active: ToolKind::Emitter,
        ..Default::default()
    };
    let mut scene = SceneObjects::default();
    scene.push_emitter(EmitterGpu::fan([0.5, 0.5], [1.0, 0.0], 0.9, 0.03));
    let input = CanvasInputState::default();

    input.handle_mouse_wheel(&mut tool, &mut scene, 100.0, 400.0);
    assert_eq!(scene.emitters[0].radius_uv(), EMITTER_RADIUS_UV_MAX);
    input.handle_mouse_wheel(&mut tool, &mut scene, 100.0, 400.0);
    assert_eq!(scene.emitters[0].radius_uv(), EMITTER_RADIUS_UV_MAX);
    input.handle_mouse_wheel(&mut tool, &mut scene, -100.0, 400.0);
    assert_eq!(scene.emitters[0].radius_uv(), EMITTER_RADIUS_UV_MIN);
}

#[test]
fn solid_tool_drags_select_move_rotate_and_delete() {
    let mut tool = ToolState {
        active: ToolKind::Solid,
        ..Default::default()
    };
    let mut scene = SceneObjects::default();
    let mut prev = None;
    let mut input = CanvasInputState::default();
    let sim_side = 400.0;

    input.pointer_uv = Some([0.30, 0.50]);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        0.0,
        MouseButton::Left,
        true,
    );
    assert!(matches!(input.drag, DragMode::CreateSolid { .. }));
    input.pointer_uv = Some([0.38, 0.50]);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        1.0,
        MouseButton::Left,
        false,
    );
    assert_eq!(scene.shapes.len(), 1);
    assert!(matches!(scene.selection, Some(Selection::Solid(0))));

    let center = scene.shapes[0].center();
    input.pointer_uv = Some(center);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        2.0,
        MouseButton::Left,
        true,
    );
    assert!(matches!(input.drag, DragMode::MoveSolid { idx: 0, .. }));
    input.pointer_uv = Some([center[0] + 0.1, center[1]]);
    input.handle_cursor_moved(&tool, &mut scene);
    assert!((scene.shapes[0].center()[0] - (center[0] + 0.1)).abs() < 1e-5);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        2.1,
        MouseButton::Left,
        false,
    );

    scene.shapes[0] = ShapeGpu::rect_from_corners([0.3, 0.45], [0.6, 0.55]);
    scene.selection = Some(Selection::Solid(0));
    let handle = super::solid_rot_handle_uv(&scene.shapes[0], sim_side).expect("rot handle");
    input.pointer_uv = Some(handle);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        3.0,
        MouseButton::Left,
        true,
    );
    assert!(matches!(input.drag, DragMode::RotateSolid { idx: 0 }));
    input.pointer_uv = Some([0.45, 0.80]);
    input.handle_cursor_moved(&tool, &mut scene);
    assert!((scene.shapes[0].angle_deg() - 90.0).abs() < 1e-3);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        3.1,
        MouseButton::Left,
        false,
    );

    input.pointer_uv = Some(scene.shapes[0].center());
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        4.0,
        MouseButton::Right,
        true,
    );
    assert!(scene.shapes.is_empty());
}

#[test]
fn emitter_tool_creates_moves_aims_and_wheel_resizes() {
    let mut tool = ToolState {
        active: ToolKind::Emitter,
        emitter_jet_power: 0.8,
        emitter_matter: crate::fluid::emitter::MatterKind::Smoke,
        ..Default::default()
    };
    let mut scene = SceneObjects::default();
    let mut prev = None;
    let mut input = CanvasInputState::default();
    let sim_side = 400.0;

    input.pointer_uv = Some([0.30, 0.50]);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        0.0,
        MouseButton::Left,
        true,
    );
    assert!(matches!(input.drag, DragMode::CreateEmitter { .. }));
    input.pointer_uv = Some([0.40, 0.50]);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        1.0,
        MouseButton::Left,
        false,
    );
    assert_eq!(scene.emitters.len(), 1);
    scene.selection = Some(Selection::Emitter(0));
    assert!(scene.emitters[0].is_directional());

    let handle = scene.emitters[0]
        .aim_handle_uv(sim_side)
        .expect("emitter aim handle");
    input.pointer_uv = Some(handle);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        2.0,
        MouseButton::Left,
        true,
    );
    assert!(matches!(input.drag, DragMode::AimEmitter { idx: 0 }));
    input.pointer_uv = Some([0.50, 0.80]);
    input.handle_cursor_moved(&tool, &mut scene);
    assert!(scene.emitters[0].dir_unit()[1] > 0.5);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        2.1,
        MouseButton::Left,
        false,
    );

    let center = scene.emitters[0].pos();
    input.pointer_uv = Some(center);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        3.0,
        MouseButton::Left,
        true,
    );
    assert!(matches!(input.drag, DragMode::MoveEmitter { idx: 0, .. }));
    input.pointer_uv = Some([center[0] + 0.05, center[1] - 0.03]);
    input.handle_cursor_moved(&tool, &mut scene);
    assert!((scene.emitters[0].pos()[0] - (center[0] + 0.05)).abs() < 1e-5);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        3.1,
        MouseButton::Left,
        false,
    );

    let r0 = scene.emitters[0].radius_uv();
    input.handle_mouse_wheel(&mut tool, &mut scene, 1.0, sim_side);
    assert!(scene.emitters[0].radius_uv() > r0);

    input.pointer_uv = Some(scene.emitters[0].pos());
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        4.0,
        MouseButton::Right,
        true,
    );
    assert!(scene.emitters.is_empty());
}

#[test]
fn boundary_tool_paints_selects_extends_and_erases() {
    let mut tool = ToolState {
        active: ToolKind::Boundary,
        boundary_brush_kind: BoundaryKind::Inflow,
        boundary_brush_pct: 25.0,
        boundary_brush_speed: 0.9,
        ..Default::default()
    };
    let mut scene = SceneObjects::default();
    let mut prev = None;
    let mut input = CanvasInputState::default();
    let sim_side = 400.0;

    input.pointer_uv = Some([0.01, 0.50]);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        0.0,
        MouseButton::Left,
        true,
    );
    assert!(matches!(input.drag, DragMode::PaintBoundary));
    assert_eq!(scene.boundary.ports.len(), 1);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        0.2,
        MouseButton::Left,
        false,
    );

    scene
        .boundary
        .set_port_inflow_mode(0, InflowMode::MachFreestream);
    tool.boundary_brush_speed = 0.3;
    tool.boundary_brush_mode = InflowMode::TotalPressurePlenum;
    let span_before = |scene: &SceneObjects| -> Vec<(BoundaryEdge, u8, u8)> {
        scene
            .boundary
            .ports
            .iter()
            .map(|p| (p.edge, p.b0, p.b1))
            .collect()
    };
    let before_drag = span_before(&scene);

    input.pointer_uv = Some([0.01, 0.50]);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        1.0,
        MouseButton::Left,
        true,
    );
    assert!(matches!(input.drag, DragMode::SelectBoundary { .. }));
    assert_eq!(scene.selected_boundary_idx(), Some(0));
    assert!((tool.boundary_brush_speed - 0.9).abs() < 1e-4);
    assert_eq!(tool.boundary_brush_mode, InflowMode::MachFreestream);
    input.pointer_uv = Some([0.01, 0.80]);
    input.handle_cursor_moved(&tool, &mut scene);
    assert!(matches!(input.drag, DragMode::PaintBoundary));
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        1.2,
        MouseButton::Left,
        false,
    );
    let after_drag = span_before(&scene);
    assert_ne!(
        before_drag, after_drag,
        "dragging a boundary port must extend or repaint its span"
    );

    input.pointer_uv = Some([0.01, 0.80]);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        2.0,
        MouseButton::Right,
        true,
    );
    assert!(matches!(input.drag, DragMode::EraseBoundary));
    input.handle_cursor_moved(&tool, &mut scene);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        2.1,
        MouseButton::Right,
        false,
    );
    assert_eq!(input.drag, DragMode::None);
    let after_erase = span_before(&scene);
    let total_bins = |spans: &[(BoundaryEdge, u8, u8)]| -> u32 {
        spans.iter().map(|(_, b0, b1)| u32::from(*b1 - *b0)).sum()
    };
    assert!(
        total_bins(&after_erase) < total_bins(&after_drag),
        "right-click erase must remove painted bins: before={after_drag:?} after={after_erase:?}"
    );

    let pct0 = tool.boundary_brush_pct;
    input.handle_mouse_wheel(&mut tool, &mut scene, 1.0, sim_side);
    assert!(tool.boundary_brush_pct > pct0);
}

#[test]
fn source_modes_cover_tracer_fuel_stir_heat_and_erase() {
    let dims = GridDims::new(64, 64);
    let mut input = CanvasInputState {
        pointer_uv: Some([0.45, 0.50]),
        ..Default::default()
    };
    let run =
        |input: &mut CanvasInputState, tool: &ToolState, mode: SolverMode, lmb: bool, rmb: bool| {
            input.lmb_down = lmb;
            input.rmb_down = rmb;
            let mut prev = Some([0.40, 0.50]);
            input.build_source_uniform(tool, &mut prev, dims, 400.0, 2, 1.0, mode)
        };

    let smoke = ToolState::default();
    let (src, on) = run(&mut input, &smoke, SolverMode::Incompressible, true, false);
    assert!(on && src.mode == 1 && src.strength == smoke.tracer_release);
    assert!((src.delta_uv[0] - 0.025).abs() < 1e-5);
    let (src, on) = run(&mut input, &smoke, SolverMode::Incompressible, false, true);
    assert!(on && src.mode == 2);

    let fuel = ToolState {
        tracer_mode: crate::tool::TracerBrushMode::Fuel,
        ..Default::default()
    };
    let (src, on) = run(&mut input, &fuel, SolverMode::Incompressible, true, false);
    assert!(on && src.mode == 7 && src.strength == fuel.tracer_release);
    let (src, on) = run(&mut input, &fuel, SolverMode::Incompressible, false, true);
    assert!(on && src.mode == 8 && src.strength == 1.0);
    let (src, on) = run(&mut input, &fuel, SolverMode::Compressible, true, false);
    assert!(
        on && src.mode == 7 && src.strength == fuel.tracer_release,
        "fuel brush works in Supersonic Reactive Euler mode"
    );
    let (src, on) = run(&mut input, &fuel, SolverMode::Compressible, false, true);
    assert!(
        on && src.mode == 8 && src.strength == 1.0,
        "fuel spark ignite works in Supersonic Reactive Euler mode"
    );

    let stir = ToolState {
        active: ToolKind::Stir,
        ..Default::default()
    };
    let (src, on) = run(&mut input, &stir, SolverMode::Incompressible, true, false);
    assert!(on && src.mode == 3 && src.strength == stir.stir_strength);
    let (src, on) = run(&mut input, &stir, SolverMode::Incompressible, false, true);
    assert!(on && src.mode == 6);

    let temp = ToolState {
        active: ToolKind::Temperature,
        ..Default::default()
    };
    let (src, on) = run(&mut input, &temp, SolverMode::Incompressible, true, false);
    assert!(on && src.mode == 4 && src.strength == temp.temp_power);
    let (src, on) = run(&mut input, &temp, SolverMode::Incompressible, false, true);
    assert!(on && src.mode == 5);

    let (_, on) = run(&mut input, &smoke, SolverMode::Incompressible, false, false);
    assert!(!on);
}

#[test]
fn panel_flags_encode_pointer_tone_tool_and_regime_bits() {
    let tool = ToolState {
        active: ToolKind::Boundary,
        ..Default::default()
    };
    let input = CanvasInputState {
        lmb_down: true,
        rmb_down: true,
        ..Default::default()
    };
    let flags = input.panel_flags(
        &tool,
        crate::config::ToneMapKind::Filmic,
        SolverMode::Compressible,
    );
    assert_ne!(flags & 1, 0);
    assert_ne!(flags & 2, 0);
    assert_eq!((flags >> 3) & 3, 1);
    assert_ne!(flags & 32, 0);
    assert_ne!(flags & 64, 0);
    assert_ne!(flags & 128, 0);
    assert_eq!(flags & 256, 0, "bit8 is unused by the display shader");

    let tracer = ToolState::default();
    let flags = input.panel_flags(
        &tracer,
        crate::config::ToneMapKind::Linear,
        SolverMode::Incompressible,
    );
    assert_eq!((flags >> 3) & 3, 2);
    assert_eq!(flags & (32 | 64 | 128 | 256), 0);
}

#[test]
fn dragging_free_body_freezes_spin_and_release_keeps_only_pointer_motion() {
    let mut tool = ToolState {
        active: ToolKind::Select,
        ..Default::default()
    };
    let mut body = ShapeGpu::circle(0.40, 0.50, 0.05);
    body.set_motion(SolidMotion::Free);
    body.set_velocity([0.3, 0.0]);
    body.set_omega(6.0);
    let mut scene = SceneObjects {
        shapes: vec![body],
        ..Default::default()
    };
    scene.selection = Some(Selection::Solid(0));
    let mut prev = None;
    let mut input = CanvasInputState {
        pointer_uv: Some([0.40, 0.50]),
        ..Default::default()
    };
    let sim_side = 400.0;

    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        0.0,
        MouseButton::Left,
        true,
    );
    assert!(matches!(input.drag, DragMode::MoveSolid { idx: 0, .. }));
    assert_eq!(input.dragged_solid_idx(), Some(0));

    input.pointer_uv = Some([0.44, 0.50]);
    input.handle_cursor_moved(&tool, &mut scene);
    input.update_solid_drag_velocities(&mut scene, 2);
    let dt_frame = FIXED_DT * 2.0;
    let drag_vx = (0.44 - 0.40) / dt_frame;
    assert_eq!(scene.shapes[0].omega(), 0.0);
    assert!((scene.shapes[0].velocity()[0] - drag_vx).abs() < 1e-3);

    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        0.1,
        MouseButton::Left,
        false,
    );
    assert_eq!(input.dragged_solid_idx(), None);
    assert_eq!(scene.shapes[0].omega(), 0.0);
    let v_release = scene.shapes[0].velocity();
    assert!(
        v_release[0] > 1.0,
        "release keeps pointer drag velocity for free body: {v_release:?}"
    );
    let angle_before = scene.shapes[0].angle_deg();
    let x_before = scene.shapes[0].center()[0];
    crate::fluid::rigid_body::step_rigid_bodies(
        &mut scene.shapes,
        &[crate::fluid::forces::SolidForceGpu::default()],
        1.0 / 60.0,
        None,
    );
    assert!(
        scene.shapes[0].center()[0] > x_before,
        "released body should glide along the pointer drag direction"
    );
    assert!(
        (scene.shapes[0].angle_deg() - angle_before).abs() < 1e-4,
        "released body must not spin from residual pre-drag omega"
    );
}

#[test]
fn rotating_body_via_handle_freezes_linear_and_angular_velocity() {
    let mut tool = ToolState {
        active: ToolKind::Select,
        ..Default::default()
    };
    let mut body = ShapeGpu::rect_rotated(0.5, 0.5, 0.12, 0.02, 0.0);
    body.set_motion(SolidMotion::Pinned);
    body.set_omega(4.0);
    let mut scene = SceneObjects {
        shapes: vec![body],
        ..Default::default()
    };
    scene.selection = Some(Selection::Solid(0));
    let mut prev = None;
    let sim_side = 400.0;
    let handle = solid_rot_handle_uv(&scene.shapes[0], sim_side).expect("rot handle");
    let mut input = CanvasInputState {
        pointer_uv: Some(handle),
        ..Default::default()
    };
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        0.0,
        MouseButton::Left,
        true,
    );
    assert!(matches!(input.drag, DragMode::RotateSolid { idx: 0 }));
    input.update_solid_drag_velocities(&mut scene, 2);
    assert_eq!(scene.shapes[0].omega(), 0.0);
    assert_eq!(scene.shapes[0].velocity(), [0.0, 0.0]);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        0.1,
        MouseButton::Left,
        false,
    );
    assert_eq!(scene.shapes[0].omega(), 0.0);
}

#[test]
fn clean_view_blocks_hidden_emitter_and_handle_hits_but_keeps_visible_solid_pick() {
    let mut tool = ToolState {
        active: ToolKind::Select,
        ..Default::default()
    };
    let mut scene = SceneObjects::default();
    scene.push_emitter(EmitterGpu::smoke([0.40, 0.50], 0.04, 0.8, [0.5, 0.5, 0.5]));
    scene.push_solid(ShapeGpu::circle(0.75, 0.50, 0.05));
    scene.selection = None;
    let mut prev = None;
    let sim_side = 400.0;
    let mut input = CanvasInputState {
        pointer_uv: Some([0.30, 0.20]),
        ..Default::default()
    };

    for clean in [false, true] {
        input.clean_view = clean;
        input.pointer_uv = Some([0.40, 0.50]);
        input.handle_mouse_button(
            &mut tool,
            &mut scene,
            &mut prev,
            sim_side,
            0.0,
            MouseButton::Left,
            true,
        );
        input.handle_mouse_button(
            &mut tool,
            &mut scene,
            &mut prev,
            sim_side,
            0.1,
            MouseButton::Left,
            false,
        );
        if clean {
            assert_eq!(
                scene.selection, None,
                "hidden emitter must not be selectable"
            );
        } else {
            assert_eq!(scene.selection, Some(Selection::Emitter(0)));
        }
        scene.selection = None;
    }

    input.clean_view = false;
    scene.selection = Some(Selection::Solid(0));
    scene.shapes[0] = ShapeGpu::rect_from_corners([0.65, 0.42], [0.85, 0.58]);
    let handle = solid_rot_handle_uv(&scene.shapes[0], sim_side).expect("rot handle");
    input.pointer_uv = Some(handle);
    input.clean_view = true;
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        0.2,
        MouseButton::Left,
        true,
    );
    assert!(
        !matches!(input.drag, DragMode::RotateSolid { .. }),
        "hidden rotation handle must not capture hits in Clean View"
    );
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        0.3,
        MouseButton::Left,
        false,
    );

    // A solid body remains visible in Clean View and stays pickable.
    scene.selection = None;
    input.pointer_uv = Some([0.75, 0.50]);
    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        sim_side,
        0.4,
        MouseButton::Left,
        true,
    );
    assert_eq!(scene.selection, Some(Selection::Solid(0)));
    assert!(matches!(input.drag, DragMode::MoveSolid { idx: 0, .. }));
}

#[test]
fn dedicated_scene_tools_do_not_pick_foreign_object_types() {
    let mut tool = ToolState {
        active: ToolKind::Solid,
        ..Default::default()
    };
    let mut scene = SceneObjects::default();
    scene.push_emitter(EmitterGpu::smoke([0.40, 0.50], 0.04, 0.8, [0.5, 0.5, 0.5]));
    scene.selection = None;
    let mut prev = None;
    let mut input = CanvasInputState {
        pointer_uv: Some([0.40, 0.50]),
        ..Default::default()
    };

    input.handle_mouse_button(
        &mut tool,
        &mut scene,
        &mut prev,
        400.0,
        0.0,
        MouseButton::Left,
        true,
    );
    assert_eq!(scene.selection, None);
    assert!(matches!(input.drag, DragMode::CreateSolid { .. }));
}
