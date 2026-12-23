use crate::config::{FIXED_DT, SolverMode};
use crate::fluid::fields::{GridDims, SourceUniform, srgb_to_oklab};
use crate::tool::{ToolKind, ToolState, TracerBrushMode};

use super::CanvasInputState;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PendingClick {
    pub pos_uv: [f32; 2],
    pub tool: ToolKind,
}

impl CanvasInputState {
    pub fn record_paint_click(&mut self, tool: ToolKind) {
        if !matches!(
            tool,
            ToolKind::Tracer | ToolKind::Stir | ToolKind::Temperature
        ) {
            return;
        }
        if let Some(pos_uv) = self.pointer_uv {
            self.pending_clicks.push(PendingClick { pos_uv, tool });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_source_uniform(
        &mut self,
        tool: &ToolState,
        prev_sim_uv: &mut Option<[f32; 2]>,
        _dims: GridDims,
        sim_side_pt: f32,
        substeps: u32,
        time_sec: f32,
        solver_mode: SolverMode,
    ) -> (SourceUniform, bool) {
        let mut src = SourceUniform {
            dt: FIXED_DT,
            ..Default::default()
        };

        let click_idx = self
            .pending_clicks
            .iter()
            .position(|click| click.tool == tool.active);
        let pending_click = click_idx.map(|idx| self.pending_clicks.remove(idx));
        let inv_steps = 1.0 / (substeps.max(1) as f32);
        let radius_uv = (tool.active_brush_radius_px() / sim_side_pt.max(1.0)).clamp(0.008, 0.25);
        let fill_src = |src: &mut SourceUniform,
                        pos: [f32; 2],
                        prev: [f32; 2],
                        mode: u32,
                        strength: f32,
                        delta: [f32; 2]| {
            src.pos_uv = pos;
            src.prev_uv = prev;
            src.delta_uv = delta;
            src.radius_uv = radius_uv;
            src.strength = strength;
            src.color_oklab = srgb_to_oklab(tool.tracer_color.resolve_rgb_f32(time_sec));
            src.mode = mode;
        };
        let synthetic_mode = match tool.active {
            ToolKind::Tracer if tool.tracer_mode == TracerBrushMode::Fuel => {
                (solver_mode != SolverMode::Compressible).then_some((7u32, tool.tracer_release))
            }
            ToolKind::Tracer => Some((1u32, tool.tracer_release)),
            ToolKind::Stir => Some((3u32, tool.stir_strength)),
            ToolKind::Temperature => Some((4u32, tool.temp_power)),
            _ => None,
        };
        let Some(pos) = self.pointer_uv else {
            if let Some(click) = pending_click
                && let Some((mode, strength)) = synthetic_mode
            {
                fill_src(
                    &mut src,
                    click.pos_uv,
                    click.pos_uv,
                    mode,
                    strength,
                    [0.0, 0.0],
                );
                if mode == 1 || mode == 7 {
                    src.dt = (FIXED_DT * 3.5).min(0.04);
                }
                *prev_sim_uv = Some(click.pos_uv);
                return (src, true);
            }
            *prev_sim_uv = None;
            return (src, false);
        };

        let just_clicked = pending_click.is_some();
        if !self.lmb_down
            && !self.rmb_down
            && let Some(click) = pending_click
        {
            let Some((mode, strength)) = synthetic_mode else {
                return (src, false);
            };
            fill_src(
                &mut src,
                click.pos_uv,
                click.pos_uv,
                mode,
                strength,
                [0.0, 0.0],
            );
            if mode == 1 || mode == 7 {
                src.dt = (FIXED_DT * 3.5).min(0.04);
            }
            *prev_sim_uv = Some(click.pos_uv);
            return (src, true);
        }

        let prev = prev_sim_uv.unwrap_or(pos);
        *prev_sim_uv = Some(pos);

        let delta = [
            (pos[0] - prev[0]) * inv_steps,
            (pos[1] - prev[1]) * inv_steps,
        ];

        let (mode, strength) = match tool.active {
            ToolKind::Tracer
                if tool.tracer_mode == TracerBrushMode::Fuel
                    && self.lmb_down
                    && solver_mode != SolverMode::Compressible =>
            {
                (7u32, tool.tracer_release)
            }
            ToolKind::Tracer
                if tool.tracer_mode == TracerBrushMode::Fuel
                    && self.rmb_down
                    && solver_mode != SolverMode::Compressible =>
            {
                (8u32, 1.0)
            }
            ToolKind::Tracer
                if tool.tracer_mode == TracerBrushMode::Fuel
                    && (self.lmb_down || self.rmb_down) =>
            {
                return (src, false);
            }
            ToolKind::Tracer if self.lmb_down => (1u32, tool.tracer_release),
            ToolKind::Tracer if self.rmb_down => (2u32, 1.0),
            ToolKind::Stir if self.lmb_down => (3u32, tool.stir_strength),
            ToolKind::Stir if self.rmb_down => (6u32, tool.stir_strength),
            ToolKind::Temperature if self.lmb_down => (4u32, tool.temp_power),
            ToolKind::Temperature if self.rmb_down => (5u32, tool.temp_power),
            _ => (0u32, 0.0),
        };

        if mode == 0 {
            return (src, false);
        }

        if (mode == 1 || mode == 7) && just_clicked {
            src.dt = (FIXED_DT * 3.5).min(0.04);
        }

        fill_src(&mut src, pos, prev, mode, strength, delta);
        (src, true)
    }
}
