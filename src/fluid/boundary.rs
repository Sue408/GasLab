use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::config::SolverMode;

pub const EDGE_BINS: usize = 64;
const EDGE_BINS_U8: u8 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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
            Self::Inflow => "Inflow",
            Self::Outflow => "Outflow",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u32)]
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum InflowMode {
    #[default]
    TotalPressurePlenum,
    MachFreestream,
}

impl InflowMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::TotalPressurePlenum => "Total pressure",
            Self::MachFreestream => "Mach freestream",
        }
    }
}

/// GPU boundary bins encode Mach-freestream mode as MACH_BIN_OFFSET + Mach.
pub const MACH_BIN_OFFSET: f32 = 10.0;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundaryPort {
    pub edge: BoundaryEdge,
    pub b0: u8,
    pub b1: u8,
    pub kind: BoundaryKind,
    pub speed: f32,
    pub inflow_mode: InflowMode,
    /// Remembers that this inflow was Mach-number driven before a Low-Mach normalization,
    /// so switching back to Supersonic restores MachFreestream instead of a plenum pressure ratio.
    #[serde(default)]
    pub mach_saved: bool,
}

impl BoundaryPort {
    pub fn t0(self) -> f32 {
        f32::from(self.b0) / EDGE_BINS as f32
    }

    pub fn t1(self) -> f32 {
        f32::from(self.b1) / EDGE_BINS as f32
    }

    pub fn center_pct(self) -> f32 {
        0.5 * (f32::from(self.b0) + f32::from(self.b1)) / EDGE_BINS as f32 * 100.0
    }

    pub fn width_pct(self) -> f32 {
        f32::from(self.b1.saturating_sub(self.b0)) / EDGE_BINS as f32 * 100.0
    }

    pub fn contains_bin(self, bin: u8) -> bool {
        bin >= self.b0 && bin < self.b1
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeHit {
    pub edge: BoundaryEdge,
    pub t: f32,
    pub bin: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BoundaryUniform {
    /// bit0 = has_outflow, bit1 = has_inflow
    pub flags: u32,
    /// edge (0..3, 4=none) | (kind << 4)
    pub hover_meta: u32,
    /// edge (0..3, 4=none) | (kind << 4)
    pub selected_meta: u32,
    pub _pad: u32,
    /// [hover_t0, hover_t1, sel_t0, sel_t1]
    pub overlay_ranges: [f32; 4],
    /// bins[k] = [left, right, top, bottom] for bin k in 0..64:
    /// > 0.0 => Inflow speed, 0.0 => Wall, < 0.0 => Outflow
    pub bins: [[f32; 4]; EDGE_BINS],
}

impl Default for BoundaryUniform {
    fn default() -> Self {
        Self::zeroed()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundaryConfig {
    pub ports: Vec<BoundaryPort>,
}

impl Default for BoundaryConfig {
    fn default() -> Self {
        Self::closed()
    }
}

impl BoundaryConfig {
    pub fn closed() -> Self {
        Self { ports: Vec::new() }
    }

    pub fn wind_tunnel(inflow_speed: f32) -> Self {
        Self::wind_tunnel_mode(inflow_speed, InflowMode::TotalPressurePlenum)
    }

    pub fn wind_tunnel_mode(inflow_speed: f32, inflow_mode: InflowMode) -> Self {
        Self {
            ports: vec![
                BoundaryPort {
                    edge: BoundaryEdge::Left,
                    b0: 0,
                    b1: EDGE_BINS_U8,
                    kind: BoundaryKind::Inflow,
                    speed: inflow_speed.clamp(0.10, 2.50),
                    inflow_mode,
                    mach_saved: inflow_mode == InflowMode::MachFreestream,
                },
                BoundaryPort {
                    edge: BoundaryEdge::Right,
                    b0: 0,
                    b1: EDGE_BINS_U8,
                    kind: BoundaryKind::Outflow,
                    speed: 0.0,
                    inflow_mode: InflowMode::default(),
                    mach_saved: false,
                },
            ],
        }
    }

    pub fn wind_tunnel_mach(mach: f32) -> Self {
        Self::wind_tunnel_mode(mach, InflowMode::MachFreestream)
    }

    /// Normalizes every inflow port for the active solver mode at a single entry point:
    /// Low-Mach hides Mach-freestream encoding and clamps speed to its input range, while
    /// Compressible restores Mach-freestream for ports that were Mach-driven before the switch.
    pub fn normalize_for_mode(&mut self, mode: SolverMode) {
        for port in &mut self.ports {
            if port.kind == BoundaryKind::Inflow {
                port.speed = port.speed.clamp(0.10, 2.50);
            }
            match mode {
                SolverMode::Incompressible => {
                    if port.inflow_mode == InflowMode::MachFreestream {
                        port.mach_saved = true;
                    }
                    port.inflow_mode = InflowMode::TotalPressurePlenum;
                }
                SolverMode::Compressible => {
                    if port.mach_saved || port.inflow_mode == InflowMode::MachFreestream {
                        port.mach_saved = true;
                        port.inflow_mode = InflowMode::MachFreestream;
                    } else {
                        port.inflow_mode = InflowMode::TotalPressurePlenum;
                    }
                }
            }
        }
    }

    pub fn open_top() -> Self {
        Self {
            ports: vec![BoundaryPort {
                edge: BoundaryEdge::Top,
                b0: 0,
                b1: EDGE_BINS_U8,
                kind: BoundaryKind::Outflow,
                speed: 0.0,
                inflow_mode: InflowMode::default(),
                mach_saved: false,
            }],
        }
    }

    /// Fully open free-field domain: all four edges are ambient Outflow (far-field absorbing
    /// sponge in Supersonic mode) for radial blast, RDE, and acoustic wave experiments.
    pub fn open_all() -> Self {
        Self {
            ports: BoundaryEdge::ALL
                .into_iter()
                .map(|edge| BoundaryPort {
                    edge,
                    b0: 0,
                    b1: EDGE_BINS_U8,
                    kind: BoundaryKind::Outflow,
                    speed: 0.0,
                    inflow_mode: InflowMode::default(),
                    mach_saved: false,
                })
                .collect(),
        }
    }

    /// Open-air lab bench: Top, Left, and Right are open ambient outflow/entrainment edges;
    /// only the Bottom edge acts as a solid bench surface.
    pub fn open_lab_bench() -> Self {
        Self {
            ports: vec![
                BoundaryPort {
                    edge: BoundaryEdge::Top,
                    b0: 0,
                    b1: EDGE_BINS_U8,
                    kind: BoundaryKind::Outflow,
                    speed: 0.0,
                    inflow_mode: InflowMode::default(),
                    mach_saved: false,
                },
                BoundaryPort {
                    edge: BoundaryEdge::Left,
                    b0: 0,
                    b1: EDGE_BINS_U8,
                    kind: BoundaryKind::Outflow,
                    speed: 0.0,
                    inflow_mode: InflowMode::default(),
                    mach_saved: false,
                },
                BoundaryPort {
                    edge: BoundaryEdge::Right,
                    b0: 0,
                    b1: EDGE_BINS_U8,
                    kind: BoundaryKind::Outflow,
                    speed: 0.0,
                    inflow_mode: InflowMode::default(),
                    mach_saved: false,
                },
            ],
        }
    }

    /// Rocket / supersonic nozzle test stand with exterior subsonic co-flow:
    /// Center left plenum (bins 20..44) drives the nozzle/combustor throttle, while top/bottom
    /// exterior subsonic plenum co-flow sweeps smoothly past the hull (mathematically well-posed
    /// for subsonic inflow, unlike over-constrained subsonic MachFreestream).
    pub fn rocket_coflow(plenum_speed: f32, coflow_plenum: f32) -> Self {
        Self {
            ports: vec![
                BoundaryPort {
                    edge: BoundaryEdge::Left,
                    b0: 0,
                    b1: 20,
                    kind: BoundaryKind::Inflow,
                    speed: coflow_plenum.clamp(0.10, 2.50),
                    inflow_mode: InflowMode::TotalPressurePlenum,
                    mach_saved: false,
                },
                BoundaryPort {
                    edge: BoundaryEdge::Left,
                    b0: 20,
                    b1: 44,
                    kind: BoundaryKind::Inflow,
                    speed: plenum_speed.clamp(0.10, 2.50),
                    inflow_mode: InflowMode::TotalPressurePlenum,
                    mach_saved: false,
                },
                BoundaryPort {
                    edge: BoundaryEdge::Left,
                    b0: 44,
                    b1: EDGE_BINS_U8,
                    kind: BoundaryKind::Inflow,
                    speed: coflow_plenum.clamp(0.10, 2.50),
                    inflow_mode: InflowMode::TotalPressurePlenum,
                    mach_saved: false,
                },
                BoundaryPort {
                    edge: BoundaryEdge::Right,
                    b0: 0,
                    b1: EDGE_BINS_U8,
                    kind: BoundaryKind::Outflow,
                    speed: 0.0,
                    inflow_mode: InflowMode::default(),
                    mach_saved: false,
                },
                BoundaryPort {
                    edge: BoundaryEdge::Top,
                    b0: 0,
                    b1: EDGE_BINS_U8,
                    kind: BoundaryKind::Outflow,
                    speed: 0.0,
                    inflow_mode: InflowMode::default(),
                    mach_saved: false,
                },
                BoundaryPort {
                    edge: BoundaryEdge::Bottom,
                    b0: 0,
                    b1: EDGE_BINS_U8,
                    kind: BoundaryKind::Outflow,
                    speed: 0.0,
                    inflow_mode: InflowMode::default(),
                    mach_saved: false,
                },
            ],
        }
    }

    /// Closed left breech with open ambient Right, Top, and Bottom (for detonation tubes & PDEs).
    pub fn open_muzzle() -> Self {
        Self {
            ports: vec![
                BoundaryPort {
                    edge: BoundaryEdge::Right,
                    b0: 0,
                    b1: EDGE_BINS_U8,
                    kind: BoundaryKind::Outflow,
                    speed: 0.0,
                    inflow_mode: InflowMode::default(),
                    mach_saved: false,
                },
                BoundaryPort {
                    edge: BoundaryEdge::Top,
                    b0: 0,
                    b1: EDGE_BINS_U8,
                    kind: BoundaryKind::Outflow,
                    speed: 0.0,
                    inflow_mode: InflowMode::default(),
                    mach_saved: false,
                },
                BoundaryPort {
                    edge: BoundaryEdge::Bottom,
                    b0: 0,
                    b1: EDGE_BINS_U8,
                    kind: BoundaryKind::Outflow,
                    speed: 0.0,
                    inflow_mode: InflowMode::default(),
                    mach_saved: false,
                },
            ],
        }
    }

    pub fn has_outflow(&self) -> bool {
        self.ports.iter().any(|p| p.kind == BoundaryKind::Outflow)
    }

    pub fn has_inflow(&self) -> bool {
        self.ports.iter().any(|p| p.kind == BoundaryKind::Inflow)
    }

    pub fn inflow_blocked_by_no_outflow(&self) -> bool {
        self.has_inflow() && !self.has_outflow()
    }

    pub fn set_port_speed(&mut self, idx: usize, speed: f32) {
        if let Some(port) = self.ports.get_mut(idx)
            && port.kind == BoundaryKind::Inflow
        {
            port.speed = speed.clamp(0.10, 2.50);
        }
    }

    pub fn set_port_inflow_mode(&mut self, idx: usize, inflow_mode: InflowMode) {
        if let Some(port) = self.ports.get_mut(idx)
            && port.kind == BoundaryKind::Inflow
        {
            port.inflow_mode = inflow_mode;
            port.mach_saved = inflow_mode == InflowMode::MachFreestream;
        }
    }

    pub fn remove_port(&mut self, idx: usize) -> bool {
        if idx >= self.ports.len() {
            return false;
        }
        self.ports.remove(idx);
        true
    }

    pub fn toggle_port_kind(&mut self, idx: usize, fallback_speed: f32) -> Option<usize> {
        let port = *self.ports.get(idx)?;
        self.ports.remove(idx);
        let next_kind = match port.kind {
            BoundaryKind::Inflow => BoundaryKind::Outflow,
            BoundaryKind::Outflow | BoundaryKind::Wall => BoundaryKind::Inflow,
        };
        let speed = if next_kind == BoundaryKind::Inflow {
            if port.speed > 0.05 {
                port.speed
            } else {
                fallback_speed
            }
        } else {
            0.0
        };
        self.paint_span_with_mode(
            port.edge,
            port.b0,
            port.b1,
            next_kind,
            speed,
            None,
            Some((port.inflow_mode, port.mach_saved)),
        )
    }

    pub fn update_port_span(
        &mut self,
        idx: usize,
        center_pct: f32,
        width_pct: f32,
    ) -> Option<usize> {
        let port = *self.ports.get(idx)?;
        self.ports.remove(idx);
        let (b0, b1) = Self::span_for_brush(center_pct / 100.0, width_pct);
        self.paint_span_with_mode(
            port.edge,
            b0,
            b1,
            port.kind,
            port.speed,
            None,
            Some((port.inflow_mode, port.mach_saved)),
        )
    }

    pub fn port_index_at(&self, edge: BoundaryEdge, bin: u8) -> Option<usize> {
        self.ports
            .iter()
            .position(|p| p.edge == edge && p.contains_bin(bin))
    }

    pub fn span_for_brush(center_t: f32, width_pct: f32) -> (u8, u8) {
        let count = ((width_pct / 100.0) * EDGE_BINS as f32)
            .round()
            .clamp(1.0, EDGE_BINS as f32) as u8;
        if count >= EDGE_BINS_U8 {
            return (0, EDGE_BINS_U8);
        }
        let center_f = center_t.clamp(0.0, 1.0) * EDGE_BINS as f32;
        let max_start = EDGE_BINS_U8 - count;
        let b0 = (center_f - f32::from(count) * 0.5)
            .round()
            .clamp(0.0, f32::from(max_start)) as u8;
        (b0, b0 + count)
    }

    /// Paints [b0, b1) on `edge` with `kind`, returning the resulting selected port index:
    /// - Carves/splits any conflicting ports (or all ports if `kind == Wall`).
    /// - Automatically merges touching or overlapping ports of the same `kind` into 1 object.
    pub fn paint_span(
        &mut self,
        edge: BoundaryEdge,
        b0: u8,
        b1: u8,
        kind: BoundaryKind,
        speed: f32,
        prev_selected: Option<usize>,
    ) -> Option<usize> {
        self.paint_span_with_mode(edge, b0, b1, kind, speed, prev_selected, None)
    }

    /// Conflict rule for merged inflow ports: MachFreestream wins over Plenum; `mach_saved`
    /// is OR-ed so provenance survives edits made while Low-Mach.
    #[allow(clippy::too_many_arguments)]
    fn paint_span_with_mode(
        &mut self,
        edge: BoundaryEdge,
        b0: u8,
        b1: u8,
        kind: BoundaryKind,
        speed: f32,
        prev_selected: Option<usize>,
        mode_fallback: Option<(InflowMode, bool)>,
    ) -> Option<usize> {
        let b0 = b0.min(EDGE_BINS_U8);
        let b1 = b1.min(EDGE_BINS_U8);
        if b0 >= b1 {
            return prev_selected.filter(|&i| i < self.ports.len());
        }

        let prev_sel = prev_selected.and_then(|i| self.ports.get(i).copied());
        let mut next = Vec::with_capacity(self.ports.len() + 2);
        let mut merge_b0 = b0;
        let mut merge_b1 = b1;
        let mut carry_mach_mode = matches!(mode_fallback, Some((InflowMode::MachFreestream, _)));
        let mut carry_mach_saved =
            mode_fallback.is_some_and(|(mode, saved)| saved || mode == InflowMode::MachFreestream);

        for p in self.ports.drain(..) {
            if p.edge != edge {
                next.push(p);
                continue;
            }
            if kind != BoundaryKind::Wall && p.kind == kind && p.b0 <= b1 && b0 <= p.b1 {
                merge_b0 = merge_b0.min(p.b0);
                merge_b1 = merge_b1.max(p.b1);
                carry_mach_mode |= p.inflow_mode == InflowMode::MachFreestream;
                carry_mach_saved |= p.mach_saved;
                continue;
            }
            // Different kind or erasing to Wall: carve [b0, b1) out of `p`
            if p.b1 <= b0 || p.b0 >= b1 {
                next.push(p);
            } else {
                if p.b0 < b0 {
                    next.push(BoundaryPort { b1: b0, ..p });
                }
                if p.b1 > b1 {
                    next.push(BoundaryPort { b0: b1, ..p });
                }
            }
        }

        let mut newly_merged = None;
        if kind != BoundaryKind::Wall {
            let inflow_mode = if carry_mach_mode {
                InflowMode::MachFreestream
            } else {
                InflowMode::TotalPressurePlenum
            };
            let mach_saved = carry_mach_saved || carry_mach_mode;
            let port = BoundaryPort {
                edge,
                b0: merge_b0,
                b1: merge_b1,
                kind,
                speed: if kind == BoundaryKind::Inflow {
                    speed.clamp(0.10, 2.50)
                } else {
                    0.0
                },
                inflow_mode,
                mach_saved,
            };
            newly_merged = Some(port);
            next.push(port);
        }

        next.sort_by_key(|p| (p.edge, p.b0));
        self.ports = next;

        if let Some(target) = newly_merged {
            self.ports
                .iter()
                .position(|p| p.edge == target.edge && p.b0 == target.b0 && p.b1 == target.b1)
        } else if let Some(prev) = prev_sel {
            self.ports
                .iter()
                .position(|p| p.edge == prev.edge && p.b0 < prev.b1 && prev.b0 < p.b1)
        } else {
            None
        }
    }

    pub fn to_uniform(
        &self,
        hover: Option<(BoundaryEdge, u8, u8, BoundaryKind)>,
        selected: Option<usize>,
    ) -> BoundaryUniform {
        let mut u = BoundaryUniform::default();
        let has_out = self.has_outflow();
        let has_in = self.has_inflow();
        u.flags = u32::from(has_out) | (u32::from(has_in) << 1);

        for p in &self.ports {
            let edge_idx = p.edge as usize;
            let val = match p.kind {
                BoundaryKind::Wall => 0.0,
                BoundaryKind::Inflow => match p.inflow_mode {
                    InflowMode::TotalPressurePlenum => p.speed.max(0.05),
                    InflowMode::MachFreestream => MACH_BIN_OFFSET + p.speed.max(0.05),
                },
                BoundaryKind::Outflow => -1.0,
            };
            for bin in u
                .bins
                .iter_mut()
                .take(usize::from(p.b1).min(EDGE_BINS))
                .skip(usize::from(p.b0))
            {
                bin[edge_idx] = val;
            }
        }

        if let Some((edge, b0, b1, kind)) = hover {
            u.hover_meta = (edge as u32) | ((kind as u32) << 4);
            u.overlay_ranges[0] = f32::from(b0) / EDGE_BINS as f32;
            u.overlay_ranges[1] = f32::from(b1) / EDGE_BINS as f32;
        } else {
            u.hover_meta = 4;
        }

        if let Some(sel) = selected.and_then(|i| self.ports.get(i).copied()) {
            u.selected_meta = (sel.edge as u32) | ((sel.kind as u32) << 4);
            u.overlay_ranges[2] = sel.t0();
            u.overlay_ranges[3] = sel.t1();
        } else {
            u.selected_meta = 4;
        }
        u
    }

    /// Detects whether a normalized sim UV coordinate lies near one of the 4 outer edges.
    pub fn hit_test_edge(uv: [f32; 2]) -> Option<EdgeHit> {
        const MARGIN: f32 = 0.14;
        let dl = uv[0];
        let dr = 1.0 - uv[0];
        let dt = uv[1];
        let db = 1.0 - uv[1];
        let min_d = dl.min(dr).min(dt).min(db);
        if min_d > MARGIN {
            return None;
        }
        let (edge, t) = if (min_d - dl).abs() < 1e-6 {
            (BoundaryEdge::Left, uv[1].clamp(0.0, 1.0))
        } else if (min_d - dr).abs() < 1e-6 {
            (BoundaryEdge::Right, uv[1].clamp(0.0, 1.0))
        } else if (min_d - dt).abs() < 1e-6 {
            (BoundaryEdge::Top, uv[0].clamp(0.0, 1.0))
        } else {
            (BoundaryEdge::Bottom, uv[0].clamp(0.0, 1.0))
        };
        let bin = ((t * EDGE_BINS as f32).floor() as u32).min((EDGE_BINS - 1) as u32) as u8;
        Some(EdgeHit { edge, t, bin })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inflow_modes_encode_explicitly_without_threshold_semantics() {
        let plenum = BoundaryConfig::wind_tunnel(0.95).to_uniform(None, None);
        assert!((plenum.bins[0][0] - 0.95).abs() < 1e-6);
        let mach = BoundaryConfig::wind_tunnel_mach(2.0).to_uniform(None, None);
        assert!((mach.bins[0][0] - (MACH_BIN_OFFSET + 2.0)).abs() < 1e-6);
        assert!((mach.bins[0][1] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn boundary_uniform_size_matches_wgsl() {
        assert_eq!(std::mem::size_of::<BoundaryUniform>(), 1056);
    }

    #[test]
    fn adjacent_and_overlapping_ports_merge_into_single_object_and_carve_splits() {
        let mut bc = BoundaryConfig::closed();
        let sel = bc.paint_span(BoundaryEdge::Left, 10, 20, BoundaryKind::Inflow, 0.8, None);
        assert_eq!(bc.ports.len(), 1);
        assert_eq!(sel, Some(0));

        // Adjacent paint [20, 30) merges into single port [10, 30)
        let sel = bc.paint_span(BoundaryEdge::Left, 20, 30, BoundaryKind::Inflow, 1.2, sel);
        assert_eq!(bc.ports.len(), 1);
        assert_eq!(bc.ports[0].b0, 10);
        assert_eq!(bc.ports[0].b1, 30);
        assert!((bc.ports[0].speed - 1.2).abs() < 1e-5);

        // Editing selected speed adjusts the entire merged object
        bc.set_port_speed(sel.unwrap(), 1.75);
        assert!((bc.ports[0].speed - 1.75).abs() < 1e-5);

        // Erasing middle [16, 22) splits cleanly into two independent ports
        bc.paint_span(BoundaryEdge::Left, 16, 22, BoundaryKind::Wall, 0.0, sel);
        assert_eq!(bc.ports.len(), 2);
        assert_eq!((bc.ports[0].b0, bc.ports[0].b1), (10, 16));
        assert_eq!((bc.ports[1].b0, bc.ports[1].b1), (22, 30));

        // Flipping kind switches Inflow -> Outflow cleanly
        let flipped = bc.toggle_port_kind(0, 0.85);
        assert_eq!(flipped, Some(0));
        assert_eq!(bc.ports[0].kind, BoundaryKind::Outflow);
    }

    #[test]
    fn span_edit_and_toggle_preserve_inflow_mode_and_mach_saved_across_modes() {
        let mut bc = BoundaryConfig::wind_tunnel_mach(2.0);
        let idx = bc.update_port_span(0, 40.0, 20.0).expect("updated port");
        assert_eq!(bc.ports[idx].inflow_mode, InflowMode::MachFreestream);
        assert!(bc.ports[idx].mach_saved);

        bc.normalize_for_mode(SolverMode::Incompressible);
        let idx = bc
            .update_port_span(idx, 45.0, 15.0)
            .expect("low-mach updated port");
        assert_eq!(bc.ports[idx].inflow_mode, InflowMode::TotalPressurePlenum);
        assert!(bc.ports[idx].mach_saved);
        assert!((bc.ports[idx].speed - 2.0).abs() < 1e-5);

        let idx = bc.toggle_port_kind(idx, 0.85).expect("to outflow");
        assert_eq!(bc.ports[idx].kind, BoundaryKind::Outflow);
        let idx = bc.toggle_port_kind(idx, 0.85).expect("back to inflow");
        assert_eq!(bc.ports[idx].kind, BoundaryKind::Inflow);
        assert_eq!(bc.ports[idx].inflow_mode, InflowMode::TotalPressurePlenum);
        assert!(bc.ports[idx].mach_saved);

        bc.normalize_for_mode(SolverMode::Compressible);
        assert_eq!(bc.ports[idx].inflow_mode, InflowMode::MachFreestream);
        assert!(bc.ports[idx].mach_saved);
        assert!((bc.ports[idx].speed - 0.85).abs() < 1e-5);
        assert_eq!(
            bc.to_uniform(None, None).bins[45 * 64 / 100][0],
            MACH_BIN_OFFSET + 0.85
        );
    }

    #[test]
    fn brush_span_reaches_full_edge_at_100_pct() {
        assert_eq!(BoundaryConfig::span_for_brush(0.3, 100.0), (0, 64));
        let (b0, b1) = BoundaryConfig::span_for_brush(0.5, 25.0);
        assert_eq!(b1 - b0, 16);
    }
}
