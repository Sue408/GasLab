use winit::keyboard::{KeyCode, ModifiersState};

use super::*;
use crate::fluid::boundary::{BoundaryConfig, BoundaryEdge, BoundaryKind};
use crate::fluid::solid::ShapeGpu;
use crate::presets::PresetId;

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
