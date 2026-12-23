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
                let mut clean = s;
                clean.xform[2] = 0.0;
                clean.xform[3] = 0.0;
                clean.meta[1] &= !1u32;
                clean
            })
            .collect();
        let emitters = scene.emitters.clone();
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
            boundary: scene.boundary.clone(),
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

#[derive(Debug, Clone)]
pub struct ProjectStore {
    pub active: ProjectRecipe,
    pub active_preset: Option<PresetId>,
    pub active_saved_idx: Option<usize>,
    pub saved: Vec<SavedProjectEntry>,
    save_dir: PathBuf,
}

impl Default for ProjectStore {
    fn default() -> Self {
        let mut store = Self {
            active: PresetId::FreeChamber.to_recipe(),
            active_preset: Some(PresetId::FreeChamber),
            active_saved_idx: None,
            saved: Vec::new(),
            save_dir: PathBuf::from(PROJECTS_DIR),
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
            save_dir,
        };
        store.refresh_saved();
        store
    }

    pub fn refresh_saved(&mut self) {
        self.saved.clear();
        let Ok(entries) = std::fs::read_dir(&self.save_dir) else {
            return;
        };
        let mut paths: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("gaslab"))
            .collect();
        paths.sort();
        for path in paths {
            if let Ok(text) = std::fs::read_to_string(&path)
                && let Ok(recipe) = serde_json::from_str::<ProjectRecipe>(&text)
            {
                self.saved.push(SavedProjectEntry { path, recipe });
            }
        }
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
        if self.active_saved_idx == Some(idx) {
            self.active_saved_idx = None;
        }
        self.refresh_saved();
        Ok(())
    }

    pub fn select_builtin(&mut self, id: PresetId) -> ProjectRecipe {
        let recipe = id.to_recipe();
        self.active = recipe.clone();
        self.active_preset = Some(id);
        self.active_saved_idx = None;
        recipe
    }

    pub fn select_saved(&mut self, idx: usize) -> Option<ProjectRecipe> {
        let recipe = self.saved.get(idx)?.recipe.clone();
        self.active = recipe.clone();
        self.active_preset = None;
        self.active_saved_idx = Some(idx);
        Some(recipe)
    }

    pub fn select_blank(&mut self, mode: SolverMode) -> ProjectRecipe {
        let recipe = ProjectRecipe::blank(mode);
        self.active = recipe.clone();
        self.active_preset = None;
        self.active_saved_idx = None;
        recipe
    }

    pub fn save_dir(&self) -> &Path {
        &self.save_dir
    }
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
}
