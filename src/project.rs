use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::{SimConfig, SolverMode, ViewKind, ViewLayoutState};
use crate::fluid::GpuFluid;
use crate::fluid::boundary::BoundaryConfig;
use crate::fluid::emitter::{EmitterGpu, MAX_EMITTERS};
use crate::fluid::solid::{MAX_SOLID_SHAPES, ShapeGpu};
use crate::presets::PresetId;
use crate::scene::SceneObjects;

pub const PROJECT_SCHEMA_VERSION: u32 = 2;
const PROJECTS_DIR: &str = "projects";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectRecipe {
    pub schema_version: u32,
    pub title: String,
    pub subtitle: String,
    pub experiment_note: String,
    pub solver_mode: SolverMode,
    pub domain_length_m: f32,
    pub default_view: ViewKind,
    pub prefers_dark_chamber: bool,
    pub buoyancy: f32,
    pub vorticity: f32,
    pub temp_relax: f32,
    pub viscosity: f32,
    pub boundary: BoundaryConfig,
    pub shapes: Vec<ShapeGpu>,
    pub emitters: Vec<EmitterGpu>,
}

impl ProjectRecipe {
    pub fn blank(solver_mode: SolverMode) -> Self {
        let is_comp = solver_mode == SolverMode::Compressible;
        Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            title: if is_comp {
                "Blank Supersonic".into()
            } else {
                "Free Chamber".into()
            },
            subtitle: if is_comp {
                "Euler · empty chamber ready for nozzles & shocks".into()
            } else {
                "Closed walls · clean canvas".into()
            },
            experiment_note: if is_comp {
                "Use Vent (5) to add an inflow & outflow, place a Wedge/Airfoil (4), and inspect Mach or Schlieren lenses."
                    .into()
            } else {
                "Drag with Smoke (1) or Heat (3) to paint fluid, or open Projects (P) to explore classic experiments."
                    .into()
            },
            solver_mode,
            domain_length_m: 1.0,
            default_view: if is_comp {
                ViewKind::Velocity
            } else {
                ViewKind::Tracer
            },
            prefers_dark_chamber: false,
            buoyancy: if is_comp { 0.0 } else { 1.70 },
            vorticity: if is_comp { 0.0 } else { 0.35 },
            temp_relax: if is_comp { 0.0 } else { 0.05 },
            viscosity: 0.0,
            boundary: BoundaryConfig::closed(),
            shapes: Vec::new(),
            emitters: Vec::new(),
        }
    }

    pub fn normalize_for_mode(&mut self) {
        self.boundary.normalize_for_mode(self.solver_mode);
        for emitter in &mut self.emitters {
            emitter.normalize_for_solver_mode(self.solver_mode);
        }
    }

    pub fn capture_from(
        base: &ProjectRecipe,
        title: String,
        sim: &SimConfig,
        views: &ViewLayoutState,
        scene: &SceneObjects,
        prefers_dark_chamber: bool,
    ) -> Self {
        assert!(
            scene.shapes.len() <= MAX_SOLID_SHAPES,
            "scene shapes exceed MAX_SOLID_SHAPES"
        );
        assert!(
            scene.emitters.len() <= MAX_EMITTERS,
            "scene emitters exceed MAX_EMITTERS"
        );
        let shapes = scene
            .shapes
            .iter()
            .map(|&s| {
                let mut clean = s.rest_state();
                clean.meta[1] &= !1u32;
                clean
            })
            .collect();
        let mut boundary = scene.boundary.clone();
        boundary.normalize_for_mode(sim.solver_mode);
        let mut emitters: Vec<EmitterGpu> = scene
            .emitters
            .iter()
            .map(|&e| e.stable_snapshot())
            .collect();
        for emitter in &mut emitters {
            emitter.normalize_for_solver_mode(sim.solver_mode);
        }
        let subtitle = format!(
            "Saved {} · {} obstacles · {} emitters",
            if sim.solver_mode == SolverMode::Compressible {
                "Supersonic"
            } else {
                "Low-Mach"
            },
            scene.shapes.len(),
            scene.emitters.len()
        );
        Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            title,
            subtitle,
            experiment_note: base.experiment_note.clone(),
            solver_mode: sim.solver_mode,
            domain_length_m: base.domain_length_m,
            default_view: views.main,
            prefers_dark_chamber,
            buoyancy: sim.buoyancy,
            vorticity: sim.vorticity,
            temp_relax: sim.temp_relax,
            viscosity: sim.viscosity,
            boundary,
            shapes,
            emitters,
        }
    }

    pub fn apply(
        &self,
        sim: &mut SimConfig,
        views: &mut ViewLayoutState,
        fluid: &mut GpuFluid,
        scene: &mut SceneObjects,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        sim.solver_mode = self.solver_mode;
        sim.buoyancy = self.buoyancy;
        sim.vorticity = self.vorticity;
        sim.temp_relax = self.temp_relax;
        sim.viscosity = self.viscosity;
        sim.paused = false;

        assert!(
            self.shapes.len() <= MAX_SOLID_SHAPES,
            "recipe shapes exceed MAX_SOLID_SHAPES"
        );
        assert!(
            self.emitters.len() <= MAX_EMITTERS,
            "recipe emitters exceed MAX_EMITTERS"
        );
        if views.main != self.default_view
            && let Some(slot) = views
                .diag_slots
                .iter()
                .position(|&v| v == self.default_view)
        {
            views.swap_with_main(slot);
        }

        scene.boundary = self.boundary.clone();
        scene.shapes = self.shapes.clone();
        scene.emitters = self.emitters.clone();
        scene.selection = None;
        scene.normalize_for_mode(self.solver_mode);

        fluid.solver_mode = self.solver_mode;
        fluid.boundary = scene.boundary.clone();
        fluid.reset(encoder);
        fluid.schedule_stats_copy(encoder);
    }
}

#[derive(Debug, Clone)]
pub struct SavedProjectEntry {
    pub path: PathBuf,
    pub recipe: ProjectRecipe,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectLoadError {
    pub file_name: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq)]
struct LiveBaseline {
    sim: SimConfig,
    views: ViewLayoutState,
    domain_m: f32,
    boundary: BoundaryConfig,
    shapes: Vec<ShapeGpu>,
    emitters: Vec<EmitterGpu>,
}

impl LiveBaseline {
    fn capture(
        sim: &SimConfig,
        views: &ViewLayoutState,
        domain_m: f32,
        scene: &SceneObjects,
    ) -> Self {
        let shapes = scene
            .shapes
            .iter()
            .map(|&s| s.configuration_key())
            .collect();
        let emitters = scene
            .emitters
            .iter()
            .map(|&e| e.stable_snapshot())
            .collect();
        Self {
            sim: sim.clone(),
            views: *views,
            domain_m,
            boundary: scene.boundary.clone(),
            shapes,
            emitters,
        }
    }

    fn matches_live(
        &self,
        sim: &SimConfig,
        views: &ViewLayoutState,
        domain_m: f32,
        scene: &SceneObjects,
    ) -> bool {
        let live = Self::capture(sim, views, domain_m, scene);
        let mut baseline_sim = self.sim.clone();
        let mut live_sim = live.sim;
        baseline_sim.paused = false;
        live_sim.paused = false;
        baseline_sim == live_sim
            && self.views == live.views
            && self.domain_m == live.domain_m
            && self.boundary == live.boundary
            && self.shapes == live.shapes
            && self.emitters == live.emitters
    }
}

#[derive(Debug, Clone)]
pub struct ProjectStore {
    pub active: ProjectRecipe,
    pub active_preset: Option<PresetId>,
    pub active_saved_idx: Option<usize>,
    pub saved: Vec<SavedProjectEntry>,
    pub load_errors: Vec<ProjectLoadError>,
    save_dir: PathBuf,
    live_baseline: Option<LiveBaseline>,
}

impl Default for ProjectStore {
    fn default() -> Self {
        let mut store = Self {
            active: PresetId::FreeChamber.to_recipe(),
            active_preset: Some(PresetId::FreeChamber),
            active_saved_idx: None,
            saved: Vec::new(),
            load_errors: Vec::new(),
            save_dir: PathBuf::from(PROJECTS_DIR),
            live_baseline: None,
        };
        store.refresh_saved();
        store
    }
}

impl ProjectStore {
    pub fn with_dir(save_dir: PathBuf) -> Self {
        let mut store = Self {
            active: PresetId::FreeChamber.to_recipe(),
            active_preset: Some(PresetId::FreeChamber),
            active_saved_idx: None,
            saved: Vec::new(),
            load_errors: Vec::new(),
            save_dir,
            live_baseline: None,
        };
        store.refresh_saved();
        store
    }

    pub fn refresh_saved(&mut self) {
        let active_path = self
            .active_saved_idx
            .and_then(|i| self.saved.get(i))
            .map(|e| e.path.clone());
        self.saved.clear();
        self.load_errors.clear();
        let Ok(entries) = std::fs::read_dir(&self.save_dir) else {
            self.active_saved_idx = None;
            return;
        };
        let mut paths: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("gaslab"))
            .collect();
        paths.sort();
        for path in paths {
            let file_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("<unknown>")
                .to_owned();
            match load_project_file(&path) {
                Ok(recipe) => self.saved.push(SavedProjectEntry { path, recipe }),
                Err(reason) => self
                    .load_errors
                    .push(ProjectLoadError { file_name, reason }),
            }
        }
        self.active_saved_idx =
            active_path.and_then(|p| self.saved.iter().position(|e| e.path == p));
    }

    pub fn save_recipe(&mut self, recipe: ProjectRecipe) -> Result<PathBuf, String> {
        std::fs::create_dir_all(&self.save_dir).map_err(|e| format!("mkdir failed: {e}"))?;
        let stem = sanitize_filename(&recipe.title);
        let mut path = self.save_dir.join(format!("{stem}.gaslab"));
        let mut n = 2usize;
        while path.exists() {
            path = self.save_dir.join(format!("{stem}_{n}.gaslab"));
            n += 1;
        }
        let json =
            serde_json::to_string_pretty(&recipe).map_err(|e| format!("serialize failed: {e}"))?;
        std::fs::write(&path, json).map_err(|e| format!("write failed: {e}"))?;
        self.active = recipe;
        self.active_preset = None;
        self.refresh_saved();
        self.active_saved_idx = self.saved.iter().position(|e| e.path == path);
        Ok(path)
    }

    pub fn delete_saved(&mut self, idx: usize) -> Result<(), String> {
        let Some(entry) = self.saved.get(idx) else {
            return Err("invalid project index".into());
        };
        std::fs::remove_file(&entry.path).map_err(|e| format!("delete failed: {e}"))?;
        self.refresh_saved();
        Ok(())
    }

    pub fn select_builtin(&mut self, id: PresetId) -> ProjectRecipe {
        let mut recipe = id.to_recipe();
        recipe.normalize_for_mode();
        self.active = recipe.clone();
        self.active_preset = Some(id);
        self.active_saved_idx = None;
        self.live_baseline = None;
        recipe
    }

    pub fn select_saved(&mut self, idx: usize) -> Option<ProjectRecipe> {
        let mut recipe = self.saved.get(idx)?.recipe.clone();
        recipe.normalize_for_mode();
        self.active = recipe.clone();
        self.active_preset = None;
        self.active_saved_idx = Some(idx);
        self.live_baseline = None;
        Some(recipe)
    }

    pub fn select_blank(&mut self, mode: SolverMode) -> ProjectRecipe {
        let mut recipe = ProjectRecipe::blank(mode);
        recipe.normalize_for_mode();
        self.active = recipe.clone();
        self.active_preset = None;
        self.active_saved_idx = None;
        self.live_baseline = None;
        recipe
    }

    pub fn capture_live_baseline(
        &mut self,
        sim: &SimConfig,
        views: &ViewLayoutState,
        scene: &SceneObjects,
    ) {
        if self.active_preset.is_none() && self.active_saved_idx.is_none() {
            self.live_baseline = None;
            return;
        }
        self.live_baseline = Some(LiveBaseline::capture(
            sim,
            views,
            self.active.domain_length_m,
            scene,
        ));
    }

    pub fn sync_active_highlight(
        &mut self,
        sim: &SimConfig,
        views: &ViewLayoutState,
        scene: &SceneObjects,
    ) {
        if self.active_preset.is_none() && self.active_saved_idx.is_none() {
            self.live_baseline = None;
            return;
        }
        let Some(baseline) = &self.live_baseline else {
            let recipe_scene = SceneObjects {
                boundary: self.active.boundary.clone(),
                shapes: self.active.shapes.clone(),
                emitters: self.active.emitters.clone(),
                ..Default::default()
            };
            let mut expected =
                LiveBaseline::capture(sim, views, self.active.domain_length_m, &recipe_scene);
            expected.sim.solver_mode = self.active.solver_mode;
            expected.sim.buoyancy = self.active.buoyancy;
            expected.sim.vorticity = self.active.vorticity;
            expected.sim.temp_relax = self.active.temp_relax;
            expected.sim.viscosity = self.active.viscosity;
            expected.domain_m = self.active.domain_length_m;
            let views_match = views.main == self.active.default_view;
            if views_match && expected.matches_live(sim, views, self.active.domain_length_m, scene)
            {
                self.live_baseline = Some(expected);
            } else {
                self.invalidate_active();
            }
            return;
        };
        if !baseline.matches_live(sim, views, self.active.domain_length_m, scene) {
            self.active_preset = None;
            self.active_saved_idx = None;
            self.live_baseline = None;
        }
    }

    pub fn invalidate_active(&mut self) {
        self.active_preset = None;
        self.active_saved_idx = None;
        self.live_baseline = None;
    }

    pub fn save_dir(&self) -> &Path {
        &self.save_dir
    }
}

fn load_project_file(path: &Path) -> Result<ProjectRecipe, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read failed: {e}"))?;
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("invalid JSON: {e}"))?;
    let version = value.get("schema_version").and_then(|v| v.as_u64());
    if version != Some(u64::from(PROJECT_SCHEMA_VERSION)) {
        let got = version.map_or_else(|| "missing".to_owned(), |v| v.to_string());
        return Err(format!(
            "unsupported schema_version {got} (expected {PROJECT_SCHEMA_VERSION})"
        ));
    }
    serde_json::from_value::<ProjectRecipe>(value)
        .map_err(|e| format!("invalid project fields: {e}"))
}

fn sanitize_filename(title: &str) -> String {
    let mut out: String = title
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    while out.contains("__") {
        out = out.replace("__", "_");
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "gaslab_project".into()
    } else {
        trimmed.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_recipe_json_roundtrip_and_store_persistence() {
        let mut recipe = PresetId::DeLavalNozzle.to_recipe();
        recipe.title = "My Nozzle Test".into();
        let json = serde_json::to_string_pretty(&recipe).expect("serialize");
        let parsed: ProjectRecipe = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed.title, recipe.title);
        assert_eq!(parsed.solver_mode, SolverMode::Compressible);
        assert_eq!(parsed.shapes.len(), recipe.shapes.len());
        assert_eq!(parsed.boundary.ports, recipe.boundary.ports);

        let tmp = std::env::temp_dir().join(format!("gaslab_proj_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let mut store = ProjectStore::with_dir(tmp.clone());
        let saved_path = store.save_recipe(recipe).expect("save recipe");
        assert!(saved_path.exists());
        assert_eq!(store.saved.len(), 1);

        let loaded = store.select_saved(0).expect("load saved");
        assert_eq!(loaded.title, "My Nozzle Test");
        store.delete_saved(0).expect("delete saved");
        assert!(store.saved.is_empty());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn active_highlight_clears_only_when_live_project_content_changes() {
        let recipe = PresetId::FreeChamber.to_recipe();
        let mut store = ProjectStore::with_dir(std::env::temp_dir().join("gaslab_never_used"));
        store.active_preset = Some(PresetId::FreeChamber);
        let mut sim = SimConfig {
            solver_mode: recipe.solver_mode,
            buoyancy: recipe.buoyancy,
            vorticity: recipe.vorticity,
            temp_relax: recipe.temp_relax,
            viscosity: recipe.viscosity,
            ..Default::default()
        };
        let views = ViewLayoutState {
            main: recipe.default_view,
            ..Default::default()
        };
        let mut scene = SceneObjects {
            boundary: recipe.boundary.clone(),
            shapes: vec![ShapeGpu::circle(0.4, 0.5, 0.05)],
            emitters: recipe.emitters.clone(),
            ..Default::default()
        };
        store.capture_live_baseline(&sim, &views, &scene);

        sim.paused = true;
        scene.selection = Some(crate::scene::Selection::Solid(0));
        scene.sync_solid_flags();
        scene.shapes[0].set_velocity([0.3, 0.0]);
        store.sync_active_highlight(&sim, &views, &scene);
        assert_eq!(store.active_preset, Some(PresetId::FreeChamber));

        sim.buoyancy += 0.1;
        store.sync_active_highlight(&sim, &views, &scene);
        assert_eq!(store.active_preset, None);

        // Re-baseline and verify view layouts and domain size also invalidate.
        store.active_preset = Some(PresetId::FreeChamber);
        store.capture_live_baseline(&sim, &views, &scene);
        store.active.domain_length_m += 0.5;
        store.sync_active_highlight(&sim, &views, &scene);
        assert_eq!(store.active_preset, None);
    }

    #[test]
    fn live_baseline_ignores_dynamic_body_pose_velocity_and_spin() {
        let recipe = PresetId::FreeChamber.to_recipe();
        let mut store = ProjectStore::with_dir(std::env::temp_dir().join("gaslab_never_used"));
        store.active_preset = Some(PresetId::FreeChamber);
        let sim = SimConfig {
            solver_mode: recipe.solver_mode,
            buoyancy: recipe.buoyancy,
            vorticity: recipe.vorticity,
            temp_relax: recipe.temp_relax,
            viscosity: recipe.viscosity,
            ..Default::default()
        };
        let views = ViewLayoutState {
            main: recipe.default_view,
            ..Default::default()
        };
        let mut rotor = ShapeGpu::rect_rotated(0.5, 0.5, 0.12, 0.02, 0.0);
        rotor.set_motion(crate::fluid::solid::SolidMotion::Pinned);
        let mut scene = SceneObjects {
            boundary: recipe.boundary.clone(),
            shapes: vec![rotor],
            emitters: recipe.emitters.clone(),
            ..Default::default()
        };
        store.capture_live_baseline(&sim, &views, &scene);

        scene.shapes[0].set_center([0.52, 0.47]);
        scene.shapes[0].set_angle_deg(72.0);
        scene.shapes[0].set_velocity([0.4, -0.2]);
        scene.shapes[0].set_omega(5.5);
        store.sync_active_highlight(&sim, &views, &scene);
        assert_eq!(store.active_preset, Some(PresetId::FreeChamber));

        scene.shapes[0].set_radius(0.09);
        store.sync_active_highlight(&sim, &views, &scene);
        assert_eq!(store.active_preset, None);
    }

    #[test]
    fn project_capture_strips_rigid_body_runtime_motion() {
        let recipe = PresetId::FreeChamber.to_recipe();
        let sim = SimConfig::default();
        let views = ViewLayoutState::default();
        let mut shape = ShapeGpu::circle(0.4, 0.5, 0.05);
        shape.set_motion(crate::fluid::solid::SolidMotion::Free);
        shape.set_velocity([1.0, -0.5]);
        shape.set_omega(3.0);
        let scene = SceneObjects {
            shapes: vec![shape],
            ..Default::default()
        };
        let saved =
            ProjectRecipe::capture_from(&recipe, "Rotating".into(), &sim, &views, &scene, false);
        assert_eq!(saved.shapes[0].velocity(), [0.0, 0.0]);
        assert_eq!(saved.shapes[0].omega(), 0.0);
    }

    #[test]
    fn project_roundtrip_preserves_rigid_motion_density_and_modulation_fields() {
        for (id, expected_motion) in [
            (PresetId::RotatingDetonation, None),
            (
                PresetId::AutorotatingRotor,
                Some(crate::fluid::solid::SolidMotion::Pinned),
            ),
            (PresetId::AcousticPhasedArray, None),
        ] {
            let mut recipe = id.to_recipe();
            if let Some(shape) = recipe.shapes.first_mut() {
                shape.set_density_ratio(7.5);
                shape.set_omega(3.25);
            }
            recipe.boundary = crate::fluid::boundary::BoundaryConfig::wind_tunnel_mach(1.8);
            if let Some(port) = recipe.boundary.ports.first_mut() {
                port.inflow_mode = crate::fluid::boundary::InflowMode::MachFreestream;
                port.mach_saved = true;
            }
            if let Some(emitter) = recipe.emitters.first_mut() {
                emitter.set_mod_mode(crate::fluid::emitter::EmitterModMode::Pulse);
                emitter.set_mod_freq(4.5);
                emitter.set_mod_phase_deg(135.0);
                emitter.set_mod_duty(0.35);
            }
            if let Some(shape) = recipe
                .shapes
                .iter()
                .find(|s| expected_motion.is_some_and(|m| s.motion() == m))
            {
                assert_eq!(shape.motion(), expected_motion.unwrap());
            }
            let text = serde_json::to_string_pretty(&recipe).expect("serialize");
            let parsed: ProjectRecipe = serde_json::from_str(&text).expect("deserialize");
            assert_eq!(
                serde_json::to_value(&parsed).unwrap(),
                serde_json::to_value(&recipe).unwrap(),
                "full recipe round-trip mismatch for {id:?}"
            );
            assert_eq!(parsed.schema_version, PROJECT_SCHEMA_VERSION);
            if let Some(shape) = parsed.shapes.first() {
                assert!((shape.density_ratio() - 7.5).abs() < 1e-5);
                assert!((shape.omega() - 3.25).abs() < 1e-5);
            }
            if let Some(emitter) = parsed.emitters.first() {
                assert_eq!(
                    emitter.mod_mode(),
                    crate::fluid::emitter::EmitterModMode::Pulse
                );
                assert!((emitter.mod_freq() - 4.5).abs() < 1e-5);
                assert!((emitter.mod_phase_deg() - 135.0).abs() < 1e-4);
                assert!((emitter.mod_duty() - 0.35).abs() < 1e-5);
            }
            assert_eq!(
                parsed
                    .boundary
                    .ports
                    .first()
                    .map(|p| (p.inflow_mode, p.mach_saved)),
                Some((crate::fluid::boundary::InflowMode::MachFreestream, true))
            );
        }
    }

    #[test]
    fn refresh_saved_reports_corrupt_and_old_schema_files_and_remaps_active_index() {
        let tmp =
            std::env::temp_dir().join(format!("gaslab_proj_errors_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let mut store = ProjectStore::with_dir(tmp.clone());
        for title in ["Alpha", "Beta", "Gamma"] {
            let mut recipe = PresetId::FreeChamber.to_recipe();
            recipe.title = title.into();
            store.save_recipe(recipe).expect("save recipe");
        }
        assert_eq!(store.saved.len(), 3);
        store.select_saved(2);
        assert_eq!(store.active_saved_idx, Some(2));

        std::fs::write(tmp.join("broken.gaslab"), "{ not json").unwrap();
        let mut old = serde_json::to_value(PresetId::FreeChamber.to_recipe()).unwrap();
        old["schema_version"] = serde_json::json!(1);
        std::fs::write(
            tmp.join("old.gaslab"),
            serde_json::to_string_pretty(&old).unwrap(),
        )
        .unwrap();

        store.refresh_saved();
        assert_eq!(store.saved.len(), 3);
        assert_eq!(store.load_errors.len(), 2);
        assert!(
            store
                .load_errors
                .iter()
                .any(|e| { e.file_name == "broken.gaslab" && e.reason.contains("invalid JSON") })
        );
        assert!(
            store
                .load_errors
                .iter()
                .any(|e| { e.file_name == "old.gaslab" && e.reason.contains("schema_version 1") })
        );
        assert_eq!(store.active_saved_idx, Some(2));

        store.delete_saved(0).expect("delete earlier project");
        assert_eq!(store.saved.len(), 2);
        assert_eq!(store.active_saved_idx, Some(1));
        assert_eq!(
            store.saved[store.active_saved_idx.unwrap()].recipe.title,
            "Gamma"
        );
        store.delete_saved(1).expect("delete active project");
        assert_eq!(store.active_saved_idx, None);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn default_session_matches_free_chamber_and_keeps_highlight() {
        let mut session = crate::session::AppSession::default();
        assert_eq!(session.projects.active_preset, Some(PresetId::FreeChamber));
        session
            .projects
            .sync_active_highlight(&session.sim, &session.views, &session.scene);
        assert_eq!(session.projects.active_preset, Some(PresetId::FreeChamber));
    }
}
