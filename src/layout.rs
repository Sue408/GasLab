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
    pub tool_rail: RectF,
    pub sim_viewport: RectF,
    pub diag_rail: Option<RectF>,
    pub diag_cards: [Option<RectF>; 4],
    pub compact_topbar: bool,
}

impl WorkspaceLayout {
    pub fn compute(width_pt: f32, height_pt: f32) -> Self {
        let width_pt = width_pt.max(320.0);
        let height_pt = height_pt.max(320.0);
        let show_diag = width_pt > 1050.0;
        let compact = width_pt <= 660.0;

        let topbar_h = 66.0;
        let pad_x = if compact { 12.0 } else { 22.0 };
        let pad_bottom = if compact { 12.0 } else { 22.0 };
        let gap = if compact { 10.0 } else { 16.0 };
        let tool_w = if compact {
            52.0
        } else if show_diag {
            66.0
        } else {
            60.0
        };
        let diag_w = 192.0;

        let topbar = RectF::new(0.0, 0.0, width_pt, topbar_h);

        let work_y = topbar_h;
        let work_h = (height_pt - topbar_h - pad_bottom).max(120.0);
        let tool_rail = RectF::new(pad_x, work_y, tool_w, work_h);

        let stage_x = tool_rail.right() + gap;
        let stage_w = if show_diag {
            (width_pt - stage_x - gap - diag_w - pad_x).max(120.0)
        } else {
            (width_pt - stage_x - pad_x).max(120.0)
        };
        let stage_outer = RectF::new(stage_x, work_y, stage_w, work_h);

        // Fit 1:1 simulation domain cleanly inside stage_outer (contain, centered).
        let sim_side = stage_outer.w.min(stage_outer.h).max(64.0);
        let sim_x = stage_outer.x + (stage_outer.w - sim_side) * 0.5;
        let sim_y = stage_outer.y + (stage_outer.h - sim_side) * 0.5;
        let sim_viewport = RectF::new(sim_x, sim_y, sim_side, sim_side);

        let (diag_rail, diag_cards) = if show_diag {
            let rail = RectF::new(stage_outer.right() + gap, work_y, diag_w, work_h);
            let inner_pad = 10.0;
            let header_h = 44.0;
            let footer_h = 34.0;
            let card_gap = 7.0;
            let avail_w = (rail.w - inner_pad * 2.0).max(40.0);
            let avail_h =
                (rail.h - inner_pad * 2.0 - header_h - footer_h - card_gap * 3.0).max(40.0);
            let card_side = avail_w.min(avail_h / 4.0).max(40.0);
            let card_x = rail.x + (rail.w - card_side) * 0.5;
            let mut y = rail.y + inner_pad + header_h;
            let mut cards = [None; 4];
            for slot in &mut cards {
                *slot = Some(RectF::new(card_x, y, card_side, card_side));
                y += card_side + card_gap;
            }
            (Some(rail), cards)
        } else {
            (None, [None; 4])
        };

        Self {
            screen_pt: [width_pt, height_pt],
            topbar,
            tool_rail,
            sim_viewport,
            diag_rail,
            diag_cards,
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
    fn sim_viewport_is_square_and_contained() {
        for (w, h) in [
            (1240.0, 880.0),
            (1600.0, 900.0),
            (900.0, 700.0),
            (640.0, 520.0),
        ] {
            let layout = WorkspaceLayout::compute(w, h);
            let sim = layout.sim_viewport;
            assert!((sim.w - sim.h).abs() < 1e-4, "sim viewport must be 1:1");
            assert!(sim.x >= layout.tool_rail.right() - 1e-4);
            assert!(sim.y >= layout.topbar.bottom() - 1e-4);
            if let Some(diag) = layout.diag_rail {
                assert!(sim.right() <= diag.x + 1e-4);
            } else {
                assert!(sim.right() <= w + 1e-4);
            }
            assert!(sim.bottom() <= h + 1e-4);
        }
    }

    #[test]
    fn diag_cards_are_square_when_wide_and_hidden_when_narrow() {
        let wide = WorkspaceLayout::compute(1240.0, 880.0);
        assert!(wide.diag_rail.is_some());
        for card in wide.diag_cards {
            let c = card.expect("card should be visible on wide window");
            assert!((c.w - c.h).abs() < 1e-4, "diag card must be 1:1");
        }

        let narrow = WorkspaceLayout::compute(980.0, 760.0);
        assert!(narrow.diag_rail.is_none());
        assert!(narrow.diag_cards.iter().all(Option::is_none));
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
}
