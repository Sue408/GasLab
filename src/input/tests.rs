use winit::event::MouseButton;

use super::*;
use crate::fluid::emitter::EmitterGpu;
use crate::fluid::fields::GridDims;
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
