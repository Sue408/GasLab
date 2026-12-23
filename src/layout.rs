#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RectF {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl RectF {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    pub fn right(self) -> f32 {
        self.x + self.w
    }

    pub fn bottom(self) -> f32 {
        self.y + self.h
    }

    pub fn scale(self, factor: f32) -> Self {
        Self {
            x: self.x * factor,
            y: self.y * factor,
            w: self.w * factor,
            h: self.h * factor,
        }
    }

    pub fn to_egui(self) -> egui::Rect {
        egui::Rect::from_min_size(egui::pos2(self.x, self.y), egui::vec2(self.w, self.h))
    }

    pub fn contains(self, p: [f32; 2]) -> bool {
        p[0] >= self.x && p[0] <= self.right() && p[1] >= self.y && p[1] <= self.bottom()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct WorkspaceLayout {
    pub screen_pt: [f32; 2],
    pub topbar: RectF,
    pub left_pane: Option<RectF>,
    pub center_stage: RectF,
    pub sim_viewport: RectF,
    pub right_pane: Option<RectF>,
    pub right_tab_h: f32,
    pub diag_cards: [Option<RectF>; 4],
    pub telemetry_anchor: [f32; 2],
    pub dock_anchor: [f32; 2],
    pub compact_topbar: bool,
}

impl WorkspaceLayout {
    pub fn compute(width_pt: f32, height_pt: f32) -> Self {
        Self::compute_with_panes(width_pt, height_pt, true, true, true)
    }

    pub fn compute_with_panes(
        width_pt: f32,
        height_pt: f32,
        left_open: bool,
        right_open: bool,
        show_diag_tiles: bool,
    ) -> Self {
        let width_pt = width_pt.max(320.0);
        let height_pt = height_pt.max(320.0);
        let compact = width_pt <= 720.0;

        let topbar_h = 48.0;
        let work_y = topbar_h;
        let work_h = (height_pt - topbar_h).max(160.0);
        let topbar = RectF::new(0.0, 0.0, width_pt, topbar_h);

        let left_w = 272.0;
        let right_w = 248.0;
        let show_right = right_open && width_pt >= 940.0;
        let show_left = left_open && width_pt >= if show_right { 1040.0 } else { 760.0 };

        let left_pane = if show_left {
            Some(RectF::new(0.0, work_y, left_w, work_h))
        } else {
            None
        };
        let right_pane = if show_right {
            Some(RectF::new(width_pt - right_w, work_y, right_w, work_h))
        } else {
            None
        };

        let stage_x = left_pane.map_or(0.0, RectF::right);
        let stage_r = right_pane.map_or(width_pt, |r| r.x);
        let center_stage = RectF::new(stage_x, work_y, (stage_r - stage_x).max(120.0), work_h);

        // Fit 1:1 simulation domain cleanly between the top Telemetry Strip and bottom Tool Dock.
        let pad_x = if compact { 12.0 } else { 20.0 };
        let pad_top = if compact { 12.0 } else { 54.0 };
        let dock_reserve = 68.0;
        let avail_w = (center_stage.w - pad_x * 2.0).max(64.0);
        let avail_h = (center_stage.h - pad_top - dock_reserve).max(64.0);
        let sim_side = avail_w.min(avail_h).max(64.0);
        let sim_x = center_stage.x + (center_stage.w - sim_side) * 0.5;
        let sim_y = center_stage.y + pad_top + (avail_h - sim_side) * 0.5;
        let sim_viewport = RectF::new(sim_x, sim_y, sim_side, sim_side);

        let right_tab_h = 38.0;
        let diag_cards = if let (Some(pane), true) = (right_pane, show_diag_tiles) {
            let body_y = pane.y + right_tab_h;
            let body_h = (pane.h - right_tab_h).max(80.0);
            let inner_pad = 10.0;
            let gap = 8.0;
            let max_w = (pane.w - inner_pad * 2.0).max(40.0);
            let max_h = ((body_h - inner_pad * 2.0 - gap * 3.0) / 4.0).max(40.0);
            let side = max_w.min(max_h);
            let total_h = side * 4.0 + gap * 3.0;
            let start_y = body_y + (body_h - total_h) * 0.5;
            let card_x = pane.x + (pane.w - side) * 0.5;
            let mut cards = [None; 4];
            for (i, slot) in cards.iter_mut().enumerate() {
                *slot = Some(RectF::new(
                    card_x,
                    start_y + i as f32 * (side + gap),
                    side,
                    side,
                ));
            }
            cards
        } else {
            [None; 4]
        };

        let telemetry_anchor = [
            center_stage.x + center_stage.w * 0.5,
            (work_y + sim_y) * 0.5,
        ];
        let dock_anchor = [
            center_stage.x + center_stage.w * 0.5,
            (sim_viewport.bottom() + height_pt) * 0.5,
        ];

        Self {
            screen_pt: [width_pt, height_pt],
            topbar,
            left_pane,
            center_stage,
            sim_viewport,
            right_pane,
            right_tab_h,
            diag_cards,
            telemetry_anchor,
            dock_anchor,
            compact_topbar: compact,
        }
    }

    pub fn map_pointer_to_sim(&self, pointer_pt: [f32; 2]) -> Option<[f32; 2]> {
        let r = self.sim_viewport;
        if !r.contains(pointer_pt) || r.w <= 0.0 || r.h <= 0.0 {
            return None;
        }
        Some([
            ((pointer_pt[0] - r.x) / r.w).clamp(0.0, 1.0),
            ((pointer_pt[1] - r.y) / r.h).clamp(0.0, 1.0),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sim_viewport_is_square_and_never_overlaps_panes() {
        for (w, h) in [
            (1240.0, 880.0),
            (1600.0, 900.0),
            (920.0, 700.0),
            (640.0, 520.0),
        ] {
            let layout = WorkspaceLayout::compute(w, h);
            let sim = layout.sim_viewport;
            assert!((sim.w - sim.h).abs() < 1e-4, "sim viewport must be 1:1");
            assert!(sim.y >= layout.topbar.bottom() - 1e-4);
            if let Some(left) = layout.left_pane {
                assert!(sim.x >= left.right() - 1e-4);
            }
            if let Some(right) = layout.right_pane {
                assert!(sim.right() <= right.x + 1e-4);
            }
            assert!(sim.bottom() <= h - 40.0);
        }
    }

    #[test]
    fn diag_cards_appear_only_when_right_pane_and_lenses_enabled() {
        let wide = WorkspaceLayout::compute_with_panes(1240.0, 880.0, true, true, true);
        assert!(wide.right_pane.is_some());
        for card in wide.diag_cards {
            let c = card.expect("card should be visible when Lenses tab active");
            assert!((c.w - c.h).abs() < 1e-4, "diag card must be 1:1");
        }

        let tune_tab = WorkspaceLayout::compute_with_panes(1240.0, 880.0, true, true, false);
        assert!(tune_tab.right_pane.is_some());
        assert!(tune_tab.diag_cards.iter().all(Option::is_none));
        // Switching between Lenses and Tune must not move or resize the sim viewport.
        assert_eq!(wide.sim_viewport, tune_tab.sim_viewport);

        let collapsed = WorkspaceLayout::compute_with_panes(1240.0, 880.0, false, false, true);
        assert!(collapsed.left_pane.is_none());
        assert!(collapsed.right_pane.is_none());
        assert!(collapsed.sim_viewport.w >= wide.sim_viewport.w);
    }

    #[test]
    fn pointer_maps_into_unit_square() {
        let layout = WorkspaceLayout::compute(1240.0, 880.0);
        let sim = layout.sim_viewport;
        let center = [sim.x + sim.w * 0.5, sim.y + sim.h * 0.5];
        let uv = layout.map_pointer_to_sim(center).expect("center inside");
        assert!((uv[0] - 0.5).abs() < 1e-5);
        assert!((uv[1] - 0.5).abs() < 1e-5);
        assert!(layout.map_pointer_to_sim([sim.x - 1.0, sim.y]).is_none());
    }

    #[test]
    fn min_window_layouts_keep_cards_legible_and_panes_non_overlapping() {
        for (w, h) in [(640.0, 520.0), (1000.0, 520.0), (1240.0, 880.0)] {
            let layout = WorkspaceLayout::compute(w, h);
            let sim = layout.sim_viewport;
            assert!(sim.x >= 0.0 && sim.y >= 0.0);
            assert!(sim.right() <= w + 1e-4 && sim.bottom() <= h + 1e-4);
            assert!(sim.w >= 64.0);
            if let Some(card) = layout.diag_cards[0] {
                assert!(card.w >= 90.0, "diag card too small at {w}x{h}: {card:?}");
                assert!(card.y >= layout.topbar.bottom());
                assert!(card.bottom() <= h);
            }
        }
        // Narrow windows collapse the tool dock to icon-only mode instead of overflowing.
        let narrow = WorkspaceLayout::compute(640.0, 520.0);
        assert!(narrow.center_stage.w < 720.0);
    }
}
