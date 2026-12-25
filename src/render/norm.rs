//! Shared display normalization bounds for the panel shader and UI colorbars.

use crate::fluid::fields::SimStats;

pub const PRESSURE_NORM_MIN: f32 = 0.05;
pub const COMP_TEMP_NORM_MIN: f32 = 0.5;
pub const LOW_MACH_SPEED_NORM_MIN: f32 = 0.25;
pub const LOW_MACH_VORT_NORM_MIN: f32 = 1.0;
pub const LOW_MACH_TEMP_NORM_MIN: f32 = 0.5;
pub const MACH_NORM_MAX: f32 = 2.6;

pub fn comp_pressure_norm(stats: SimStats) -> f32 {
    stats.max_pressure.max(PRESSURE_NORM_MIN)
}

pub fn comp_temp_norm(stats: SimStats) -> f32 {
    stats
        .min_temp
        .abs()
        .max(stats.max_temp.abs())
        .max(COMP_TEMP_NORM_MIN)
}

pub fn low_mach_speed_norm(stats: SimStats) -> f32 {
    stats.max_speed.max(LOW_MACH_SPEED_NORM_MIN)
}

pub fn low_mach_pressure_norm(stats: SimStats) -> f32 {
    stats.max_pressure.max(PRESSURE_NORM_MIN)
}

pub fn low_mach_vort_norm(stats: SimStats) -> f32 {
    stats.max_vort.max(LOW_MACH_VORT_NORM_MIN)
}

pub fn low_mach_temp_norms(stats: SimStats) -> (f32, f32) {
    (
        (-stats.min_temp).max(LOW_MACH_TEMP_NORM_MIN),
        stats.max_temp.max(LOW_MACH_TEMP_NORM_MIN),
    )
}

pub fn wgsl_constants() -> String {
    format!(
        "const NORM_PRESSURE_MIN: f32 = {PRESSURE_NORM_MIN:?};\n\
         const NORM_COMP_TEMP_MIN: f32 = {COMP_TEMP_NORM_MIN:?};\n\
         const NORM_LOW_SPEED_MIN: f32 = {LOW_MACH_SPEED_NORM_MIN:?};\n\
         const NORM_LOW_VORT_MIN: f32 = {LOW_MACH_VORT_NORM_MIN:?};\n\
         const NORM_LOW_TEMP_MIN: f32 = {LOW_MACH_TEMP_NORM_MIN:?};\n\
         const NORM_MACH_MAX: f32 = {MACH_NORM_MAX:?};\n"
    )
}

pub fn inject_wgsl(src: &str) -> String {
    const MARKER: &str = "// __DISPLAY_NORMS__";
    assert!(
        src.contains(MARKER),
        "display shader is missing // __DISPLAY_NORMS__ marker"
    );
    src.replacen(MARKER, &wgsl_constants(), 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fluid::tracer_f16::display_shader;

    #[test]
    fn wgsl_injection_is_single_source_and_complete() {
        let src = inject_wgsl("// __DISPLAY_NORMS__\nfn f() {}");
        assert!(src.contains(&format!(
            "const NORM_PRESSURE_MIN: f32 = {PRESSURE_NORM_MIN:?};"
        )));
        assert!(src.contains(&format!("const NORM_MACH_MAX: f32 = {MACH_NORM_MAX:?};")));
        assert!(!src.contains("__DISPLAY_NORMS__"));

        for f16 in [false, true] {
            let shader = display_shader(f16);
            assert!(!shader.contains("__DISPLAY_NORMS__"));
            assert!(shader.contains("const NORM_COMP_TEMP_MIN: f32 = 0.5;"));
        }
    }

    #[test]
    fn normalization_floors_keep_shader_and_colorbar_aligned() {
        let stats = SimStats::default();
        assert_eq!(comp_pressure_norm(stats), PRESSURE_NORM_MIN);
        assert_eq!(comp_temp_norm(stats), COMP_TEMP_NORM_MIN);
        assert_eq!(low_mach_speed_norm(stats), LOW_MACH_SPEED_NORM_MIN);
        assert_eq!(low_mach_pressure_norm(stats), PRESSURE_NORM_MIN);
        assert_eq!(low_mach_vort_norm(stats), LOW_MACH_VORT_NORM_MIN);
        assert_eq!(
            low_mach_temp_norms(stats),
            (LOW_MACH_TEMP_NORM_MIN, LOW_MACH_TEMP_NORM_MIN)
        );

        let hot = SimStats {
            min_temp: -0.75,
            max_temp: 2.25,
            max_pressure: 0.4,
            max_speed: 1.5,
            max_vort: 12.0,
            ..Default::default()
        };
        assert_eq!(comp_temp_norm(hot), 2.25);
        assert_eq!(comp_pressure_norm(hot), 0.4);
        assert_eq!(low_mach_speed_norm(hot), 1.5);
        assert_eq!(low_mach_vort_norm(hot), 12.0);
        assert_eq!(low_mach_temp_norms(hot), (0.75, 2.25));
    }
}
