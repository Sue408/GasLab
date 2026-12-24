//! Analytical and standard-case verification harness for M4 numeric convergence work.

mod analytic;
mod cases_compressible;
mod cases_incompressible;
mod cases_wall;
mod cases_wedge;
mod fields;
mod metrics;

pub use analytic::{
    GAMMA, P_AMB, Prim, SodExact, conserved_to_prim, oblique_post_shock_pressure_ratio,
    oblique_post_shock_rho, oblique_shock_beta, taylor_green_velocity, thermal_mode, vortex_prim,
};
pub use cases_compressible::{
    SodResult, VortexResult, order_pairs, run_isentropic_vortex, run_sod,
};
pub use cases_incompressible::{
    PLUME_TARGET_Y, PlumeResult, THERMAL_TOTAL_TIME, TRACER_BLOB_T, TgDtMode, TgResult,
    ThermalResult, TracerResult, UNIFORM_FLOW_U, order_rows, run_plume_arrival, run_taylor_green,
    run_thermal_mode, run_uniform_flow_tracer,
};
pub use cases_wall::{WallProjectionResult, run_wall_projection};
pub use cases_wedge::{WEDGE_MACH, WEDGE_THETA_DEG, WedgeResult, run_wedge};
pub use fields::{
    read_conserved, read_pressure, read_temperature, read_tracer, read_u, read_v, reset_fluid,
    run_steps, solid_fraction_cpu, upload,
};
pub use metrics::{DivStats, Norms, face_divergence, norms, order};

#[cfg(test)]
mod tests;
