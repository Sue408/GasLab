#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum BoundaryKind {
    Wall = 0,
    Inflow = 1,
    Outflow = 2,
}

impl BoundaryKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Wall => "Wall",
            Self::Inflow => "In",
            Self::Outflow => "Out",
        }
    }

    pub const fn cycle_next(self) -> Self {
        match self {
            Self::Wall => Self::Inflow,
            Self::Inflow => Self::Outflow,
            Self::Outflow => Self::Wall,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryEdge {
    Left = 0,
    Right = 1,
    Top = 2,
    Bottom = 3,
}

impl BoundaryEdge {
    pub const ALL: [Self; 4] = [Self::Left, Self::Right, Self::Top, Self::Bottom];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Left => "Left",
            Self::Right => "Right",
            Self::Top => "Top",
            Self::Bottom => "Bottom",
        }
    }

    pub const fn opposite(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
            Self::Top => Self::Bottom,
            Self::Bottom => Self::Top,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundaryConfig {
    pub left: BoundaryKind,
    pub right: BoundaryKind,
    pub top: BoundaryKind,
    pub bottom: BoundaryKind,
    pub inflow_speed: f32,
}

impl Default for BoundaryConfig {
    fn default() -> Self {
        Self::closed()
    }
}

impl BoundaryConfig {
    pub const fn closed() -> Self {
        Self {
            left: BoundaryKind::Wall,
            right: BoundaryKind::Wall,
            top: BoundaryKind::Wall,
            bottom: BoundaryKind::Wall,
            inflow_speed: 0.85,
        }
    }

    pub const fn wind_tunnel(inflow_speed: f32) -> Self {
        Self {
            left: BoundaryKind::Inflow,
            right: BoundaryKind::Outflow,
            top: BoundaryKind::Wall,
            bottom: BoundaryKind::Wall,
            inflow_speed,
        }
    }

    pub const fn open_top(inflow_speed: f32) -> Self {
        Self {
            left: BoundaryKind::Wall,
            right: BoundaryKind::Wall,
            top: BoundaryKind::Outflow,
            bottom: BoundaryKind::Wall,
            inflow_speed,
        }
    }

    pub const fn get(self, edge: BoundaryEdge) -> BoundaryKind {
        match edge {
            BoundaryEdge::Left => self.left,
            BoundaryEdge::Right => self.right,
            BoundaryEdge::Top => self.top,
            BoundaryEdge::Bottom => self.bottom,
        }
    }

    fn set_raw(&mut self, edge: BoundaryEdge, kind: BoundaryKind) {
        match edge {
            BoundaryEdge::Left => self.left = kind,
            BoundaryEdge::Right => self.right = kind,
            BoundaryEdge::Top => self.top = kind,
            BoundaryEdge::Bottom => self.bottom = kind,
        }
    }

    pub const fn has_outflow(self) -> bool {
        matches!(self.left, BoundaryKind::Outflow)
            || matches!(self.right, BoundaryKind::Outflow)
            || matches!(self.top, BoundaryKind::Outflow)
            || matches!(self.bottom, BoundaryKind::Outflow)
    }

    pub const fn has_inflow(self) -> bool {
        matches!(self.left, BoundaryKind::Inflow)
            || matches!(self.right, BoundaryKind::Inflow)
            || matches!(self.top, BoundaryKind::Inflow)
            || matches!(self.bottom, BoundaryKind::Inflow)
    }

    /// Sets an edge while enforcing incompressible well-posedness:
    /// - Setting an edge to Inflow with no Outflow automatically opens the opposite edge.
    /// - Closing the last Outflow while Inflow edges remain resets those Inflow edges to Wall.
    pub fn set_edge(&mut self, edge: BoundaryEdge, kind: BoundaryKind) {
        self.set_raw(edge, kind);
        match kind {
            BoundaryKind::Inflow => {
                if !self.has_outflow() {
                    self.set_raw(edge.opposite(), BoundaryKind::Outflow);
                }
            }
            BoundaryKind::Wall => {
                if !self.has_outflow() && self.has_inflow() {
                    for e in BoundaryEdge::ALL {
                        if self.get(e) == BoundaryKind::Inflow {
                            self.set_raw(e, BoundaryKind::Wall);
                        }
                    }
                }
            }
            BoundaryKind::Outflow => {}
        }
    }

    pub fn cycle_edge(&mut self, edge: BoundaryEdge) {
        let next = self.get(edge).cycle_next();
        self.set_edge(edge, next);
    }

    pub const fn pack(self) -> u32 {
        (self.left as u32)
            | ((self.right as u32) << 2)
            | ((self.top as u32) << 4)
            | ((self.bottom as u32) << 6)
    }

    /// Detects whether a normalized sim UV coordinate lies near one of the 4 outer edges.
    pub fn hit_test_edge(uv: [f32; 2]) -> Option<BoundaryEdge> {
        const MARGIN: f32 = 0.14;
        let dl = uv[0];
        let dr = 1.0 - uv[0];
        let dt = uv[1];
        let db = 1.0 - uv[1];
        let min_d = dl.min(dr).min(dt).min(db);
        if min_d > MARGIN {
            return None;
        }
        if (min_d - dl).abs() < 1e-6 {
            Some(BoundaryEdge::Left)
        } else if (min_d - dr).abs() < 1e-6 {
            Some(BoundaryEdge::Right)
        } else if (min_d - dt).abs() < 1e-6 {
            Some(BoundaryEdge::Top)
        } else {
            Some(BoundaryEdge::Bottom)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inflow_auto_opens_opposite_edge_and_closing_last_outflow_clears_inflow() {
        let mut bc = BoundaryConfig::closed();
        bc.set_edge(BoundaryEdge::Left, BoundaryKind::Inflow);
        assert_eq!(bc.left, BoundaryKind::Inflow);
        assert_eq!(bc.right, BoundaryKind::Outflow);
        assert!(bc.has_outflow());

        // Closing the only Outflow edge resets active Inflow to Wall for mass conservation.
        bc.set_edge(BoundaryEdge::Right, BoundaryKind::Wall);
        assert_eq!(bc.left, BoundaryKind::Wall);
        assert_eq!(bc.right, BoundaryKind::Wall);
        assert!(!bc.has_inflow());
    }

    #[test]
    fn pack_matches_wgsl_bit_layout() {
        let bc = BoundaryConfig {
            left: BoundaryKind::Inflow,
            right: BoundaryKind::Outflow,
            top: BoundaryKind::Wall,
            bottom: BoundaryKind::Outflow,
            inflow_speed: 1.0,
        };
        let p = bc.pack();
        assert_eq!(p & 3, 1);
        assert_eq!((p >> 2) & 3, 2);
        assert_eq!((p >> 4) & 3, 0);
        assert_eq!((p >> 6) & 3, 2);
    }

    #[test]
    fn edge_hit_test_identifies_four_borders_and_ignores_center() {
        assert_eq!(
            BoundaryConfig::hit_test_edge([0.04, 0.5]),
            Some(BoundaryEdge::Left)
        );
        assert_eq!(
            BoundaryConfig::hit_test_edge([0.96, 0.5]),
            Some(BoundaryEdge::Right)
        );
        assert_eq!(
            BoundaryConfig::hit_test_edge([0.5, 0.05]),
            Some(BoundaryEdge::Top)
        );
        assert_eq!(
            BoundaryConfig::hit_test_edge([0.5, 0.95]),
            Some(BoundaryEdge::Bottom)
        );
        assert_eq!(BoundaryConfig::hit_test_edge([0.5, 0.5]), None);
    }
}
